//! The PNG reader behind the compile splash (`VICTORY_METAL_COMPILE_SPLASH_GATE`):
//! the title's own `xbs_splash.png`, read from disk at run time.
//!
//! Only what such a splash needs: 8-bit gray, gray+alpha, RGB and RGBA,
//! not interlaced. Every other form is refused, never guessed. Each length
//! is bounds-checked and each chunk CRC-checked, so a corrupt, truncated or
//! oversized file is an error and never a panic or an unbounded allocation.

use std::fmt;

/// The longest side accepted, on each axis.
pub(super) const MAX_SIDE: u32 = 4096;
/// The largest image accepted: 4096 x 4096 pixels (64 MiB as RGBA).
pub(super) const MAX_PIXELS: u64 = MAX_SIDE as u64 * MAX_SIDE as u64;

const SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// Decoded pixels, 4 bytes per pixel in R, G, B, A order, rows top first.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct RgbaImage {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) rgba: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PngError {
    Signature,
    Truncated,
    Crc,
    Header,
    Unsupported(&'static str),
    TooLarge,
    Data,
}

impl fmt::Display for PngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Signature => f.write_str("not a PNG file"),
            Self::Truncated => f.write_str("truncated PNG"),
            Self::Crc => f.write_str("PNG chunk CRC mismatch"),
            Self::Header => f.write_str("invalid PNG header"),
            Self::Unsupported(what) => write!(f, "unsupported PNG ({what})"),
            Self::TooLarge => write!(f, "PNG wider or taller than {MAX_SIDE} or larger than {MAX_PIXELS} pixels"),
            Self::Data => f.write_str("corrupt PNG image data"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Header {
    width: u32,
    height: u32,
    channels: usize,
}

impl Header {
    fn parse(data: &[u8], max_pixels: u64) -> Result<Self, PngError> {
        let [w0, w1, w2, w3, h0, h1, h2, h3, depth, color, compression, filter, interlace] =
            <[u8; 13]>::try_from(data).map_err(|_| PngError::Header)?;
        let width = u32::from_be_bytes([w0, w1, w2, w3]);
        let height = u32::from_be_bytes([h0, h1, h2, h3]);
        if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
            return Err(PngError::Header);
        }
        if compression != 0 || filter != 0 {
            return Err(PngError::Header);
        }
        let channels = match color {
            0 => 1,
            2 => 3,
            4 => 2,
            6 => 4,
            3 => return Err(PngError::Unsupported("palette")),
            _ => return Err(PngError::Header),
        };
        if depth != 8 {
            return Err(PngError::Unsupported("bit depth other than 8"));
        }
        match interlace {
            0 => {}
            1 => return Err(PngError::Unsupported("interlaced")),
            _ => return Err(PngError::Header),
        }
        if width > MAX_SIDE || height > MAX_SIDE || u64::from(width) * u64::from(height) > max_pixels {
            return Err(PngError::TooLarge);
        }
        Ok(Self { width, height, channels })
    }

    /// Bytes of one filtered scanline: the filter byte, then the pixels.
    fn stride(&self) -> Result<usize, PngError> {
        (self.width as usize)
            .checked_mul(self.channels)
            .and_then(|row| row.checked_add(1))
            .ok_or(PngError::TooLarge)
    }
}

/// Decodes `bytes` as a PNG of at most `max_pixels` pixels.
pub(super) fn decode(bytes: &[u8], max_pixels: u64) -> Result<RgbaImage, PngError> {
    let mut rest = bytes.strip_prefix(SIGNATURE).ok_or(PngError::Signature)?;
    let mut header = None;
    let mut idat = Vec::new();
    loop {
        let (kind, data, next) = next_chunk(rest)?;
        rest = next;
        match &kind {
            b"IHDR" if header.is_none() => header = Some(Header::parse(data, max_pixels)?),
            b"IHDR" => return Err(PngError::Header),
            // IHDR comes first.
            _ if header.is_none() => return Err(PngError::Header),
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            // A suggested palette of a truecolor image; palette images are refused above.
            b"PLTE" => {}
            // An unknown critical chunk changes the meaning of the image.
            _ if kind[0].is_ascii_uppercase() => return Err(PngError::Unsupported("critical chunk")),
            _ => {}
        }
    }
    let header = header.ok_or(PngError::Header)?;
    let stride = header.stride()?;
    let expected = stride.checked_mul(header.height as usize).ok_or(PngError::TooLarge)?;
    let mut raw = inflate_exact(&idat, expected).ok_or(PngError::Data)?;
    unfilter(&mut raw, stride, header.channels)?;
    let mut rgba = Vec::with_capacity(header.width as usize * header.height as usize * 4);
    for row in raw.chunks_exact(stride) {
        for px in row[1..].chunks_exact(header.channels) {
            match *px {
                [g] => rgba.extend_from_slice(&[g, g, g, 255]),
                [g, a] => rgba.extend_from_slice(&[g, g, g, a]),
                [r, g, b] => rgba.extend_from_slice(&[r, g, b, 255]),
                _ => rgba.extend_from_slice(px),
            }
        }
    }
    Ok(RgbaImage { width: header.width, height: header.height, rgba })
}

/// One chunk: its type, its data and the bytes after it. The CRC covers
/// the type and the data.
fn next_chunk(bytes: &[u8]) -> Result<([u8; 4], &[u8], &[u8]), PngError> {
    let len = bytes.get(..4).ok_or(PngError::Truncated)?;
    let len = u32::from_be_bytes([len[0], len[1], len[2], len[3]]);
    if len > i32::MAX as u32 {
        return Err(PngError::Data);
    }
    let end = (len as usize).checked_add(8).ok_or(PngError::Truncated)?;
    let crc_end = end.checked_add(4).ok_or(PngError::Truncated)?;
    let body = bytes.get(4..end).ok_or(PngError::Truncated)?;
    let crc = bytes.get(end..crc_end).ok_or(PngError::Truncated)?;
    if zlib_rs::crc32::crc32(0, body) != u32::from_be_bytes([crc[0], crc[1], crc[2], crc[3]]) {
        return Err(PngError::Crc);
    }
    let kind = [body[0], body[1], body[2], body[3]];
    Ok((kind, &body[4..], &bytes[crc_end..]))
}

/// Inflates a zlib stream to exactly `expected` bytes, growing the output
/// as data arrives instead of trusting the declared size up front.
/// Truncated, corrupt, short and over-long streams are `None`.
fn inflate_exact(source: &[u8], expected: usize) -> Option<Vec<u8>> {
    if source.is_empty() {
        return None;
    }
    let mut state = zlib_rs::Inflate::new(true, 15);
    let mut out = Vec::new();
    let (mut in_pos, mut out_pos) = (0usize, 0usize);
    loop {
        if out_pos == expected {
            // The stream must end here: one more byte of output is too long.
            let mut extra = [0u8; 1];
            let status = state
                .decompress(&source[in_pos..], &mut extra, zlib_rs::InflateFlush::NoFlush)
                .ok()?;
            return (status == zlib_rs::Status::StreamEnd && state.total_out() as usize == expected)
                .then_some(out);
        }
        if out_pos == out.len() {
            let next_len = if out.is_empty() {
                expected.min(source.len().saturating_mul(4).max(4096))
            } else {
                out.len().saturating_mul(2).min(expected)
            };
            out.resize(next_len, 0);
        }
        let status = state
            .decompress(&source[in_pos..], &mut out[out_pos..], zlib_rs::InflateFlush::NoFlush)
            .ok()?;
        let next_in = state.total_in() as usize;
        let next_out = state.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => {
                out.truncate(next_out);
                return (next_out == expected).then_some(out);
            }
            zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                in_pos = next_in;
                out_pos = next_out;
            }
            zlib_rs::Status::Ok | zlib_rs::Status::BufError => return None,
        }
    }
}

/// Undoes the per-scanline filters in place. `bpp` is bytes per pixel.
fn unfilter(raw: &mut [u8], stride: usize, bpp: usize) -> Result<(), PngError> {
    let row_len = stride - 1;
    let zero = vec![0u8; row_len];
    for start in (0..raw.len()).step_by(stride) {
        let (before, current) = raw.split_at_mut(start + 1);
        let filter = before[start];
        let current = &mut current[..row_len];
        let prior: &[u8] = if start == 0 { &zero } else { &before[start + 1 - stride..start] };
        match filter {
            0 => {}
            1 => {
                for i in bpp..row_len {
                    current[i] = current[i].wrapping_add(current[i - bpp]);
                }
            }
            2 => {
                for (byte, &up) in current.iter_mut().zip(prior) {
                    *byte = byte.wrapping_add(up);
                }
            }
            3 => {
                for i in 0..row_len {
                    let left = if i >= bpp { current[i - bpp] } else { 0 };
                    let average = ((u16::from(left) + u16::from(prior[i])) / 2) as u8;
                    current[i] = current[i].wrapping_add(average);
                }
            }
            4 => {
                for i in 0..row_len {
                    let (left, up_left) = if i >= bpp { (current[i - bpp], prior[i - bpp]) } else { (0, 0) };
                    current[i] = current[i].wrapping_add(paeth(left, prior[i], up_left));
                }
            }
            _ => return Err(PngError::Data),
        }
    }
    Ok(())
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = i16::from(a) + i16::from(b) - i16::from(c);
    let (pa, pb, pc) = ((p - i16::from(a)).abs(), (p - i16::from(b)).abs(), (p - i16::from(c)).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        png.extend((data.len() as u32).to_be_bytes());
        let start = png.len();
        png.extend(kind);
        png.extend(data);
        let crc = zlib_rs::crc32::crc32(0, &png[start..]);
        png.extend(crc.to_be_bytes());
    }

    fn filter_row(filter: u8, row: &[u8], prior: &[u8], bpp: usize) -> Vec<u8> {
        let mut out = vec![filter];
        for i in 0..row.len() {
            let left = if i >= bpp { row[i - bpp] } else { 0 };
            let up = prior[i];
            let up_left = if i >= bpp { prior[i - bpp] } else { 0 };
            let predicted = match filter {
                0 => 0,
                1 => left,
                2 => up,
                3 => ((u16::from(left) + u16::from(up)) / 2) as u8,
                4 => paeth(left, up, up_left),
                _ => unreachable!(),
            };
            out.push(row[i].wrapping_sub(predicted));
        }
        out
    }

    fn deflate(raw: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; zlib_rs::compress_bound(raw.len())];
        let (data, rc) = zlib_rs::compress_slice(&mut buf, raw, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        data.to_vec()
    }

    fn header(width: u32, height: u32, depth: u8, color: u8, interlace: u8) -> Vec<u8> {
        let mut ihdr = Vec::new();
        ihdr.extend(width.to_be_bytes());
        ihdr.extend(height.to_be_bytes());
        ihdr.extend([depth, color, 0, 0, interlace]);
        ihdr
    }

    /// A PNG of `rows` (unfiltered pixel bytes) with one filter per row,
    /// its IDAT split into `idat_parts` chunks.
    fn encode(width: u32, color: u8, rows: &[Vec<u8>], filters: &[u8], idat_parts: usize) -> Vec<u8> {
        let bpp = rows[0].len() / width as usize;
        let mut raw = Vec::new();
        let zero = vec![0u8; rows[0].len()];
        for (y, row) in rows.iter().enumerate() {
            let prior = if y == 0 { &zero } else { &rows[y - 1] };
            raw.extend(filter_row(filters[y % filters.len()], row, prior, bpp));
        }
        build(&header(width, rows.len() as u32, 8, color, 0), &deflate(&raw), idat_parts)
    }

    fn build(ihdr: &[u8], idat: &[u8], idat_parts: usize) -> Vec<u8> {
        let mut png = SIGNATURE.to_vec();
        chunk(&mut png, b"IHDR", ihdr);
        chunk(&mut png, b"tEXt", b"Comment\0test");
        for part in idat.chunks(idat.len().div_ceil(idat_parts.max(1)).max(1)) {
            chunk(&mut png, b"IDAT", part);
        }
        chunk(&mut png, b"IEND", &[]);
        png
    }

    /// Deterministic pixel bytes with structure, so every filter predicts something.
    fn pattern(width: usize, height: usize, channels: usize) -> Vec<Vec<u8>> {
        (0..height)
            .map(|y| {
                (0..width * channels)
                    .map(|i| ((i * 37 + y * 91 + (i * y) % 13) % 256) as u8)
                    .collect()
            })
            .collect()
    }

    fn rgba_of(rows: &[Vec<u8>], channels: usize) -> Vec<u8> {
        rows.iter()
            .flat_map(|row| row.chunks_exact(channels))
            .flat_map(|px| match *px {
                [g] => [g, g, g, 255],
                [g, a] => [g, g, g, a],
                [r, g, b] => [r, g, b, 255],
                [r, g, b, a] => [r, g, b, a],
                _ => unreachable!(),
            })
            .collect()
    }

    #[test]
    fn rgb_decodes_under_each_filter() {
        let rows = pattern(7, 5, 3);
        for filter in 0..=4 {
            let png = encode(7, 2, &rows, &[filter], 1);
            let image = decode(&png, MAX_PIXELS).unwrap();
            assert_eq!((image.width, image.height), (7, 5));
            assert_eq!(image.rgba, rgba_of(&rows, 3), "filter {filter}");
        }
    }

    #[test]
    fn rgba_decodes_with_mixed_filters_and_split_idat() {
        let rows = pattern(9, 11, 4);
        let png = encode(9, 6, &rows, &[0, 1, 2, 3, 4, 4, 3, 2, 1], 4);
        let image = decode(&png, MAX_PIXELS).unwrap();
        assert_eq!(image.rgba, rgba_of(&rows, 4));
    }

    #[test]
    fn gray_and_gray_alpha_expand_to_rgba() {
        let gray = pattern(5, 3, 1);
        assert_eq!(decode(&encode(5, 0, &gray, &[4], 1), MAX_PIXELS).unwrap().rgba, rgba_of(&gray, 1));
        let gray_alpha = pattern(5, 3, 2);
        assert_eq!(decode(&encode(5, 4, &gray_alpha, &[3], 2), MAX_PIXELS).unwrap().rgba, rgba_of(&gray_alpha, 2));
    }

    #[test]
    fn one_pixel_image_decodes() {
        let rows = vec![vec![1, 2, 3, 4]];
        let image = decode(&encode(1, 6, &rows, &[4], 1), MAX_PIXELS).unwrap();
        assert_eq!(image, RgbaImage { width: 1, height: 1, rgba: vec![1, 2, 3, 4] });
    }

    #[test]
    fn every_truncation_is_an_error_not_a_panic() {
        let png = encode(6, 2, &pattern(6, 4, 3), &[1, 4], 2);
        for len in 0..png.len() {
            assert!(decode(&png[..len], MAX_PIXELS).is_err(), "prefix of {len} bytes");
        }
        assert_eq!(decode(&png[..8], MAX_PIXELS), Err(PngError::Truncated));
        assert_eq!(decode(b"GIF89a....", MAX_PIXELS), Err(PngError::Signature));
    }

    #[test]
    fn corrupt_bytes_never_panic() {
        let png = encode(4, 6, &pattern(4, 4, 4), &[2, 4], 2);
        for i in 0..png.len() {
            for flip in [0x01, 0x80, 0xff] {
                let mut bad = png.clone();
                bad[i] ^= flip;
                let _ = decode(&bad, MAX_PIXELS);
            }
        }
        // A flipped data byte is caught by its chunk CRC.
        let mut bad = png.clone();
        let last_idat_byte = png.len() - 12 - 5;
        bad[last_idat_byte] ^= 0x55;
        assert_eq!(decode(&bad, MAX_PIXELS), Err(PngError::Crc));
    }

    #[test]
    fn invalid_filter_and_short_or_long_data_are_rejected() {
        // Filter type 5 does not exist.
        let raw = [5u8, 1, 2, 3];
        assert_eq!(decode(&build(&header(1, 1, 8, 2, 0), &deflate(&raw), 1), MAX_PIXELS), Err(PngError::Data));
        // One row short and one byte long.
        let short = [0u8, 1, 2, 3];
        assert_eq!(decode(&build(&header(1, 2, 8, 2, 0), &deflate(&short), 1), MAX_PIXELS), Err(PngError::Data));
        let long = [0u8, 1, 2, 3, 4];
        assert_eq!(decode(&build(&header(1, 1, 8, 2, 0), &deflate(&long), 1), MAX_PIXELS), Err(PngError::Data));
        // Not zlib at all, and no IDAT at all.
        assert_eq!(decode(&build(&header(1, 1, 8, 2, 0), &[1, 2, 3, 4], 1), MAX_PIXELS), Err(PngError::Data));
        let mut no_idat = SIGNATURE.to_vec();
        chunk(&mut no_idat, b"IHDR", &header(1, 1, 8, 2, 0));
        chunk(&mut no_idat, b"IEND", &[]);
        assert_eq!(decode(&no_idat, MAX_PIXELS), Err(PngError::Data));
    }

    #[test]
    fn oversized_and_unsupported_headers_are_refused() {
        let idat = deflate(&[0, 0, 0, 0]);
        let refused = |ihdr: Vec<u8>, max| decode(&build(&ihdr, &idat, 1), max);
        assert_eq!(refused(header(4097, 4096, 8, 2, 0), MAX_PIXELS), Err(PngError::TooLarge));
        assert_eq!(refused(header(u32::MAX, 1, 8, 2, 0), MAX_PIXELS), Err(PngError::Header));
        assert_eq!(refused(header(65_536, 65_536, 8, 6, 0), MAX_PIXELS), Err(PngError::TooLarge));
        assert_eq!(refused(header(2, 2, 8, 2, 0), 3), Err(PngError::TooLarge));
        // Each side is capped on its own, not only the area.
        assert_eq!(refused(header(MAX_SIDE + 1, 1, 8, 2, 0), MAX_PIXELS), Err(PngError::TooLarge));
        assert_eq!(refused(header(1, MAX_SIDE + 1, 8, 2, 0), MAX_PIXELS), Err(PngError::TooLarge));
        assert_eq!(refused(header(1_000_000, 16, 8, 2, 0), MAX_PIXELS), Err(PngError::TooLarge));
        assert_eq!(refused(header(0, 1, 8, 2, 0), MAX_PIXELS), Err(PngError::Header));
        assert_eq!(refused(header(1, 1, 16, 2, 0), MAX_PIXELS), Err(PngError::Unsupported("bit depth other than 8")));
        assert_eq!(refused(header(1, 1, 8, 3, 0), MAX_PIXELS), Err(PngError::Unsupported("palette")));
        assert_eq!(refused(header(1, 1, 8, 2, 1), MAX_PIXELS), Err(PngError::Unsupported("interlaced")));
        assert_eq!(refused(header(1, 1, 8, 5, 0), MAX_PIXELS), Err(PngError::Header));
        let mut short_ihdr = header(1, 1, 8, 2, 0);
        short_ihdr.pop();
        assert_eq!(refused(short_ihdr, MAX_PIXELS), Err(PngError::Header));
    }

    #[test]
    fn chunk_order_and_unknown_critical_chunks_are_checked() {
        let mut idat_first = SIGNATURE.to_vec();
        chunk(&mut idat_first, b"IDAT", &deflate(&[0, 1, 2, 3]));
        chunk(&mut idat_first, b"IHDR", &header(1, 1, 8, 2, 0));
        chunk(&mut idat_first, b"IEND", &[]);
        assert_eq!(decode(&idat_first, MAX_PIXELS), Err(PngError::Header));

        let mut critical = SIGNATURE.to_vec();
        chunk(&mut critical, b"IHDR", &header(1, 1, 8, 2, 0));
        chunk(&mut critical, b"ZZZZ", &[]);
        chunk(&mut critical, b"IDAT", &deflate(&[0, 1, 2, 3]));
        chunk(&mut critical, b"IEND", &[]);
        assert_eq!(decode(&critical, MAX_PIXELS), Err(PngError::Unsupported("critical chunk")));

        let mut huge_len = SIGNATURE.to_vec();
        huge_len.extend(u32::MAX.to_be_bytes());
        huge_len.extend(b"IHDR");
        assert_eq!(decode(&huge_len, MAX_PIXELS), Err(PngError::Data));
    }

    #[test]
    fn paeth_matches_the_specification() {
        assert_eq!(paeth(0, 0, 0), 0);
        assert_eq!(paeth(10, 20, 10), 20);
        assert_eq!(paeth(20, 10, 10), 20);
        assert_eq!(paeth(10, 10, 20), 10);
        assert_eq!(paeth(255, 0, 128), 128);
        assert_eq!(paeth(100, 200, 255), 100);
    }
}
