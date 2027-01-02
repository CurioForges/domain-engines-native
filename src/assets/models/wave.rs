use super::{Error, Result};

pub(super) struct Pcm {
    pub samples: Vec<f32>,
    #[cfg(feature = "audio-cpp")]
    pub channels: i32,
    #[cfg(feature = "audio-cpp")]
    pub sample_rate: i32,
}

pub(super) fn read_pcm(
    wav: &[u8],
    sample_rate: Option<u32>,
    allow_float: bool,
    allowed_channels: &[u16],
    container_condition: &'static str,
    pcm_condition: &'static str,
) -> Result<Pcm> {
    if wav.get(..4) != Some(b"RIFF") || wav.get(8..12) != Some(b"WAVE") {
        return Err(Error::UnsupportedCondition(container_condition));
    }
    let mut rest = &wav[12..];
    let mut format = None;
    let mut data = None;
    while let Some((header, chunks)) = rest.split_at_checked(8) {
        let len = u32::from_le_bytes(header[4..].try_into().expect("chunk size")) as usize;
        let Some((chunk, tail)) = chunks.split_at_checked(len) else {
            return Err(Error::InvalidInput("truncated WAV chunk"));
        };
        match &header[..4] {
            b"fmt " => format = Some(chunk),
            b"data" => data = Some(chunk),
            _ => {}
        }
        if format.is_some() && data.is_some() {
            break;
        }
        rest = tail
            .get(len % 2..)
            .ok_or(Error::InvalidInput("WAV chunk padding"))?;
    }
    let format = format
        .and_then(|chunk| chunk.get(..16))
        .ok_or(Error::InvalidInput("WAV format"))?;
    let data = data.ok_or(Error::InvalidInput("WAV samples"))?;
    let channels = u16::from_le_bytes([format[2], format[3]]);
    let rate = u32::from_le_bytes(format[4..8].try_into().unwrap());
    let pcm16 = format[..2] == [1, 0] && format[14..16] == [16, 0];
    let float32 = allow_float && format[..2] == [3, 0] && format[14..16] == [32, 0];
    if !(pcm16 || float32)
        || rate == 0
        || rate > i32::MAX as u32
        || sample_rate.is_some_and(|expected| expected != rate)
        || !allowed_channels.contains(&channels)
    {
        return Err(Error::UnsupportedCondition(pcm_condition));
    }
    let sample_bytes = if pcm16 { 2 } else { 4 };
    if data.is_empty()
        || !data
            .len()
            .is_multiple_of(sample_bytes * usize::from(channels))
    {
        return Err(Error::InvalidInput("incomplete WAV samples"));
    }
    Ok(Pcm {
        samples: if pcm16 {
            data.chunks_exact(2)
                .map(|sample| f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0)
                .collect()
        } else {
            data.chunks_exact(4)
                .map(|sample| f32::from_le_bytes(sample.try_into().unwrap()))
                .collect()
        },
        #[cfg(feature = "audio-cpp")]
        channels: i32::from(channels),
        #[cfg(feature = "audio-cpp")]
        sample_rate: rate as i32,
    })
}

#[cfg(feature = "audio-cpp")]
pub(super) fn write_float(path: &str, audio: crate::audio_cpp::Audio<'_>) -> Result<u64> {
    use std::{
        fs::File,
        io::{BufWriter, Write},
    };

    let write = || -> std::io::Result<u64> {
        let data_size = size_of_val(audio.samples);
        let riff_size = u32::try_from(48 + data_size)
            .map_err(|_| std::io::Error::other("audio exceeds RIFF size"))?;
        let rate = audio.sample_rate as u32;
        let channels = audio.channels as u16;
        let align = channels * 4;
        let frames = data_size as u32 / u32::from(align);
        let mut file = BufWriter::new(File::create(path)?);
        file.write_all(b"RIFF")?;
        file.write_all(&riff_size.to_le_bytes())?;
        file.write_all(b"WAVEfmt \x10\0\0\0\x03\0")?;
        file.write_all(&channels.to_le_bytes())?;
        file.write_all(&rate.to_le_bytes())?;
        file.write_all(&(rate * u32::from(align)).to_le_bytes())?;
        file.write_all(&align.to_le_bytes())?;
        file.write_all(&32u16.to_le_bytes())?;
        file.write_all(b"fact\x04\0\0\0")?;
        file.write_all(&frames.to_le_bytes())?;
        file.write_all(b"data")?;
        file.write_all(&(data_size as u32).to_le_bytes())?;
        for sample in audio.samples {
            file.write_all(&sample.to_le_bytes())?;
        }
        file.flush()?;
        Ok(u64::from(frames))
    };
    write().map_err(|error| Error::OutputPublishFailed(error.to_string()))
}
