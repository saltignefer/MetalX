# BCPack BC1–BC7 decoding

The decoder preserves the packed entropy-model lookup and 256-block strip
reconstruction. The lane scheduler tracks each lane's symbol budget for
the request, stops reading finished lanes and reconstructs omitted flush
zeros. BC2 uses its fifteen-lane layout. BC7 dictionary entries consume
all 32 indices. The decoder accepts zero padding after the terminal states
and rejects nonzero tails.

## Provenance

The changes follow Darner's normalized source, adapted from Mandy
[revision cb947eac](https://github.com/ProjectLeonida/mandy/pull/2567) and
public MIT BC2 constants from Xbox2Windows
[revision d049001a](https://github.com/R0Y00/Xbox2Windows/pull/3293).
See [third-party notices](bcpack-third-party.md). The existing binary
format tables are unchanged.

The synthetic packed inputs in `bcpack_goldens/` are Darner's independent
goldens. They contain 950 synthetic symbol-encoder streams and 126
synthetic compressor/decompressor roundtrips, with expected FNV-1a hashes
from the independent GDK decoder. No title data or decoded images are stored.

Run `cargo test -p victory-formats bcpack`. The seven independent format
suites cover 1,076 streams including dictionary and history references,
fragment resets, omitted flush zeros, and streams with up to 1,024 blocks.
