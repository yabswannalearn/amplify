//! Saved delay per speaker, stored as `delay_ms<TAB>device name` lines.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub fn default_path() -> Result<PathBuf, String> {
    let base = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
        .ok_or("can't find a config folder (APPDATA or HOME is not set)")?;
    Ok(base.join("amplify").join("delays.txt"))
}

pub fn load(path: &Path) -> Result<HashMap<String, u32>, String> {
    if !path.exists() {
        return Ok(HashMap::new());
    }
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(parse(&text))
}

pub fn save(path: &Path, delays: &HashMap<String, u32>) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    fs::write(path, format_delays(delays)).map_err(|e| format!("{}: {e}", path.display()))
}

fn parse(text: &str) -> HashMap<String, u32> {
    let mut delays = HashMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let parsed = line
            .split_once('\t')
            .and_then(|(ms, name)| Some((name.to_string(), ms.trim().parse().ok()?)));
        match parsed {
            Some((name, ms)) => {
                delays.insert(name, ms);
            }
            None => eprintln!("warning: ignoring bad line in delays file: {line}"),
        }
    }
    delays
}

fn format_delays(delays: &HashMap<String, u32>) -> String {
    let mut names: Vec<&String> = delays.keys().collect();
    names.sort();
    names
        .iter()
        .map(|name| format!("{}\t{name}\n", delays[*name]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_names_with_spaces_and_brackets() {
        let mut delays = HashMap::new();
        delays.insert("Headphones (JBL Flip 6)".to_string(), 120);
        delays.insert("Speaker (Sony SRS-XB13)".to_string(), 0);
        assert_eq!(parse(&format_delays(&delays)), delays);
    }

    #[test]
    fn skips_bad_lines() {
        let delays = parse("abc\tSpeaker A\n80\tSpeaker B\nno tab here\n");
        assert_eq!(delays.len(), 1);
        assert_eq!(delays["Speaker B"], 80);
    }
}
