//! haul as a program has it, on the system it finds.

use std::path::Path;

use haul::{Config, Hauler, Rank, Read};

/// Requirement: the reads go by the best way the system allows, and where that
/// is forbidden by another. Which it is to be depends on the machine: where
/// `HAUL_SYSTEM` is set, it is that.
#[test]
fn it_reads_by_the_best_way_there_is() {
    let hauler = Hauler::new(Config::default()).unwrap();
    if let Ok(known) = std::env::var("HAUL_SYSTEM") {
        assert_eq!(hauler.system(), known);
    }

    let name = format!("haul-system-{}", std::process::id());
    let path = std::env::temp_dir().join(name);
    let bytes: Vec<u8> = (0..3_000_000u32).map(|at| (at % 251) as u8).collect();
    std::fs::write(&path, &bytes).unwrap();
    let file = hauler.open(Path::new(&path)).unwrap();
    let reads: Vec<Read> = (0..1000)
        .map(|i| Read {
            file,
            at: i * 2987,
            len: 10_000,
            rank: Rank::default(),
            tag: i * 2987,
        })
        .collect();
    hauler.submit(&reads, &mut Vec::new()).unwrap();
    for _ in &reads {
        let done = hauler.next().unwrap();
        assert_eq!(done.data.unwrap()[..], bytes[done.tag as usize..][..10_000]);
    }
    std::fs::remove_file(path).unwrap();
}

/// Requirement: a file the system compresses, which it does not read as the
/// others, gives the same bytes.
#[test]
#[cfg(windows)]
fn a_compressed_file_is_read_too() {
    use std::os::windows::fs::MetadataExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_COMPRESSED;

    let name = format!("haul-compressed-{}", std::process::id());
    let path = std::env::temp_dir().join(name);
    let bytes: Vec<u8> = (0..1_000_000u32).map(|at| (at % 251) as u8).collect();
    std::fs::write(&path, []).unwrap();
    let compact = std::process::Command::new("compact")
        .args(["/c", "/q"])
        .arg(&path)
        .output();
    compact.unwrap();
    std::fs::write(&path, &bytes).unwrap();
    let attributes = path.metadata().unwrap().file_attributes();
    if attributes & FILE_ATTRIBUTE_COMPRESSED == 0 {
        println!("{} is on a disk that does not compress", path.display());
        std::fs::remove_file(path).unwrap();
        return;
    }

    let hauler = Hauler::new(Config::default()).unwrap();
    let file = hauler.open(&path).unwrap();
    let read = |tag| Read {
        file,
        at: tag * 3000,
        len: 5000,
        rank: Rank::default(),
        tag,
    };
    let reads: Vec<Read> = (0..300).map(read).collect();
    hauler.submit(&reads, &mut Vec::new()).unwrap();
    for _ in &reads {
        let done = hauler.next().unwrap();
        let at = done.tag as usize * 3000;
        assert_eq!(done.data.unwrap()[..], bytes[at..][..5000]);
    }
    std::fs::remove_file(path).unwrap();
}
