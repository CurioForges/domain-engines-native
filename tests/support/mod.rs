use atelier_native_backends::whisper;
use std::path::Path;

pub fn pcm_wav(path: &Path) -> Vec<f32> {
    let wav = std::fs::read(path).unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    let mut cursor = 12;
    while cursor + 8 <= wav.len() {
        let size = u32::from_le_bytes(wav[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
        let chunk = &wav[cursor + 8..cursor + 8 + size];
        match &wav[cursor..cursor + 4] {
            b"fmt " => {
                assert_eq!(&chunk[0..4], &[1, 0, 1, 0]);
                assert_eq!(
                    u32::from_le_bytes(chunk[4..8].try_into().unwrap()),
                    whisper::SAMPLE_RATE
                );
                assert_eq!(&chunk[14..16], &[16, 0]);
            }
            b"data" => {
                return chunk
                    .chunks_exact(2)
                    .map(|sample| {
                        f32::from(i16::from_le_bytes(sample.try_into().unwrap())) / 32768.0
                    })
                    .collect();
            }
            _ => {}
        }
        cursor += 8 + size + (size % 2);
    }
    panic!("WAV data chunk missing")
}
