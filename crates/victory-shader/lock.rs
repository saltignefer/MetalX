// Cargo's generated lockfile entries used to version translated shaders.

/// The lock entries (`name version source checksum`, sorted) of every package `root` depends
/// on, directly or not; `root`'s own entry is left out (its sources are hashed whole). A
/// package outside that set, an app's or a test tool's, changes nothing here.
/// Keep this in sync with scripts/macos/shader_cache_lock_diff.py.
pub fn dependency_entries(lock: &str, root: &str) -> Vec<String> {
    #[derive(Default)]
    struct Package {
        name: String,
        version: String,
        source: String,
        checksum: String,
        dependencies: Vec<String>,
    }
    let mut packages: Vec<Package> = Vec::new();
    let mut in_dependencies = false;
    for line in lock.lines().map(str::trim) {
        if line == "[[package]]" {
            packages.push(Package::default());
            in_dependencies = false;
            continue;
        }
        let Some(p) = packages.last_mut() else { continue };
        if in_dependencies {
            if line.starts_with(']') {
                in_dependencies = false;
            } else {
                p.dependencies.push(line.trim_end_matches(',').trim_matches('"').to_owned());
            }
            continue;
        }
        let Some((key, value)) = line.split_once(" = ") else { continue };
        let value = value.trim_matches('"');
        match key {
            "name" => p.name = value.to_owned(),
            "version" => p.version = value.to_owned(),
            "source" => p.source = value.to_owned(),
            "checksum" => p.checksum = value.to_owned(),
            "dependencies" => {
                // `dependencies = [` then one per line, or `[]`.
                in_dependencies = !value.ends_with(']');
            }
            _ => {}
        }
    }
    // Cargo adds the version and source when necessary to identify a dependency.
    let find = |dependency: &str| {
        let mut words = dependency.split_whitespace();
        let name = words.next().unwrap_or_default();
        let version = words.next();
        let source = words.next().and_then(|s| s.strip_prefix('(')?.strip_suffix(')'));
        packages.iter().position(|p| {
            p.name == name
                && version.is_none_or(|v| p.version == v)
                && source.is_none_or(|s| p.source == s || p.source.split_once('#').is_some_and(|(url, _)| url == s))
        })
    };
    let mut seen = vec![false; packages.len()];
    let root = find(root).expect("translator package is in the lockfile");
    let mut todo = vec![root];
    seen[root] = true;
    let mut entries = Vec::new();
    while let Some(at) = todo.pop() {
        for dependency in &packages[at].dependencies {
            let next = find(dependency).expect("dependency package is in the lockfile");
            if !std::mem::replace(&mut seen[next], true) {
                let p = &packages[next];
                let entry = [&p.name, &p.version, &p.source, &p.checksum]
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join(" ");
                entries.push(entry);
                todo.push(next);
            }
        }
    }
    entries.sort();
    entries
}
