use super::{NOT_AVAILABLE, check, raw};
use crate::{Error, Result, ggml::native_string};
use std::{
    ffi::c_void,
    ptr::{NonNull, null},
    slice,
};

#[derive(Debug, Clone, Copy)]
pub struct Audio<'a> {
    pub samples: &'a [f32],
    pub sample_rate: i32,
    pub channels: i32,
}

pub struct StreamAudio {
    pub samples: Vec<f32>,
    pub sample_rate: i32,
    pub channels: i32,
}

impl StreamAudio {
    pub fn as_audio(&self) -> Audio<'_> {
        Audio {
            samples: &self.samples,
            sample_rate: self.sample_rate,
            channels: self.channels,
        }
    }
}

pub(super) unsafe fn copy_event_audio(
    api: &raw::Api,
    event: *const raw::audiocpp_event,
) -> Result<Option<StreamAudio>> {
    let view = ResultView {
        api,
        raw: unsafe { api.audiocpp_event_as_result(event) },
    };
    Ok(view.audio()?.map(|audio| StreamAudio {
        samples: audio.samples.to_vec(),
        sample_rate: audio.sample_rate,
        channels: audio.channels,
    }))
}

impl Audio<'_> {
    pub(super) fn frames(&self) -> Result<usize> {
        let channels = usize::try_from(self.channels)
            .ok()
            .filter(|&n| n != 0)
            .ok_or(Error::Invalid("audio.cpp PCM channel count"))?;
        if !self.samples.len().is_multiple_of(channels) {
            return Err(Error::Invalid("audio.cpp PCM has an incomplete frame"));
        }
        Ok(self.samples.len() / channels)
    }
}

#[derive(Debug, PartialEq)]
pub struct Segment {
    pub start_sample: i64,
    pub end_sample: i64,
    pub confidence: f32,
    pub text: String,
}

#[derive(Debug, PartialEq)]
pub struct SpeakerTurn {
    pub start_sample: i64,
    pub end_sample: i64,
    pub speaker_id: String,
    pub confidence: f32,
    pub text: String,
}

#[derive(Debug)]
pub struct VoiceActivity {
    pub kind: i32,
    pub sample: i64,
    pub probability: f32,
}

pub struct NativeResult {
    api: &'static raw::Api,
    raw: NonNull<raw::audiocpp_result>,
}

impl NativeResult {
    pub(super) fn new(api: &'static raw::Api, raw: NonNull<raw::audiocpp_result>) -> Self {
        Self { api, raw }
    }

    pub fn view(&self) -> ResultView<'_> {
        ResultView {
            api: self.api,
            raw: self.raw.as_ptr(),
        }
    }
}

impl Drop for NativeResult {
    fn drop(&mut self) {
        unsafe { self.api.audiocpp_result_free(self.raw.as_ptr()) };
    }
}

pub struct StreamEvent {
    api: &'static raw::Api,
    raw: NonNull<raw::audiocpp_event>,
}

impl StreamEvent {
    pub(super) fn new(api: &'static raw::Api, raw: NonNull<raw::audiocpp_event>) -> Self {
        Self { api, raw }
    }

    pub fn view(&self) -> ResultView<'_> {
        ResultView {
            api: self.api,
            raw: unsafe { self.api.audiocpp_event_as_result(self.raw.as_ptr()) },
        }
    }

    pub fn is_final(&self) -> bool {
        unsafe { self.api.audiocpp_event_is_final(self.raw.as_ptr()) != 0 }
    }

    pub fn voice_activity(&self) -> Result<Vec<VoiceActivity>> {
        let event = self.raw.as_ptr();
        let api = self.api;
        (0..unsafe { api.audiocpp_event_voice_activity_count(event) })
            .map(|index| {
                let (mut kind, mut sample, mut probability) = (0, 0, 0.0);
                check(api, "audiocpp_event_voice_activity", unsafe {
                    api.audiocpp_event_voice_activity(
                        event,
                        index,
                        &mut kind,
                        &mut sample,
                        &mut probability,
                    )
                })?;
                Ok(VoiceActivity {
                    kind,
                    sample,
                    probability,
                })
            })
            .collect()
    }
}

impl Drop for StreamEvent {
    fn drop(&mut self) {
        unsafe { self.api.audiocpp_event_free(self.raw.as_ptr()) };
    }
}

pub struct ResultView<'a> {
    api: &'a raw::Api,
    raw: *const raw::audiocpp_result,
}

pub struct OutputArtifact<'a> {
    pub kind: i32,
    pub id: String,
    pub payload: &'a [u8],
    pub metadata: Vec<(String, String)>,
}

impl ResultView<'_> {
    pub fn segments(&self) -> Result<Vec<Segment>> {
        (0..unsafe { self.api.audiocpp_result_segment_count(self.raw) })
            .map(|index| {
                let (mut start_sample, mut end_sample, mut confidence, mut text) =
                    (0, 0, 0.0, null());
                check(self.api, "audiocpp_result_segment", unsafe {
                    self.api.audiocpp_result_segment(
                        self.raw,
                        index,
                        &mut start_sample,
                        &mut end_sample,
                        &mut confidence,
                        &mut text,
                    )
                })?;
                Ok(Segment {
                    start_sample,
                    end_sample,
                    confidence,
                    text: unsafe { native_string(text) },
                })
            })
            .collect()
    }

    pub fn speaker_turns(&self) -> Result<Vec<SpeakerTurn>> {
        (0..unsafe { self.api.audiocpp_result_speaker_turn_count(self.raw) })
            .map(|index| {
                let (mut start_sample, mut end_sample, mut speaker_id, mut confidence, mut text) =
                    (0, 0, null(), 0.0, null());
                check(self.api, "audiocpp_result_speaker_turn", unsafe {
                    self.api.audiocpp_result_speaker_turn(
                        self.raw,
                        index,
                        &mut start_sample,
                        &mut end_sample,
                        &mut speaker_id,
                        &mut confidence,
                        &mut text,
                    )
                })?;
                Ok(SpeakerTurn {
                    start_sample,
                    end_sample,
                    speaker_id: unsafe { native_string(speaker_id) },
                    confidence,
                    text: unsafe { native_string(text) },
                })
            })
            .collect()
    }

    pub fn text(&self) -> Result<Option<(String, String)>> {
        let (mut text, mut language) = (null(), null());
        let status = unsafe {
            self.api
                .audiocpp_result_text(self.raw, &mut text, &mut language)
        };
        if status == NOT_AVAILABLE {
            return Ok(None);
        }
        check(self.api, "audiocpp_result_text", status)?;
        Ok(Some(unsafe {
            (native_string(text), native_string(language))
        }))
    }

    pub fn custom_schema(&self) -> Result<Option<(String, String)>> {
        let (mut schema, mut json) = (null(), null());
        let status = unsafe {
            self.api
                .audiocpp_result_custom_schema(self.raw, &mut schema, &mut json)
        };
        if status == NOT_AVAILABLE {
            return Ok(None);
        }
        check(self.api, "audiocpp_result_custom_schema", status)?;
        Ok(Some(unsafe {
            (native_string(schema), native_string(json))
        }))
    }

    pub fn audio(&self) -> Result<Option<Audio<'_>>> {
        let (mut samples, mut frames, mut rate, mut channels) = (null(), 0, 0, 0);
        let status = unsafe {
            self.api.audiocpp_result_audio(
                self.raw,
                &mut samples,
                &mut frames,
                &mut rate,
                &mut channels,
            )
        };
        if status == NOT_AVAILABLE {
            return Ok(None);
        }
        check(self.api, "audiocpp_result_audio", status)?;
        Ok(Some(unsafe {
            self.audio_view(samples, frames, rate, channels)?
        }))
    }

    pub fn named_audio(&self) -> Result<Vec<(String, Audio<'_>)>> {
        (0..unsafe { self.api.audiocpp_result_named_audio_count(self.raw) })
            .map(|index| {
                let (mut id, mut samples, mut frames, mut rate, mut channels) =
                    (null(), null(), 0, 0, 0);
                check(self.api, "audiocpp_result_named_audio", unsafe {
                    self.api.audiocpp_result_named_audio(
                        self.raw,
                        index,
                        &mut id,
                        &mut samples,
                        &mut frames,
                        &mut rate,
                        &mut channels,
                    )
                })?;
                Ok(unsafe {
                    (
                        native_string(id),
                        self.audio_view(samples, frames, rate, channels)?,
                    )
                })
            })
            .collect()
    }

    pub fn artifacts(&self) -> Result<Vec<OutputArtifact<'_>>> {
        let api = self.api;
        let result = self.raw;
        (0..unsafe { api.audiocpp_result_artifact_count(result) })
            .map(|index| {
                let (mut kind, mut id, mut payload, mut bytes): (i32, _, *const c_void, usize) =
                    (0, null(), null(), 0);
                check(api, "audiocpp_result_artifact", unsafe {
                    api.audiocpp_result_artifact(
                        result,
                        index,
                        &mut kind,
                        &mut id,
                        &mut payload,
                        &mut bytes,
                    )
                })?;
                let metadata =
                    (0..unsafe { api.audiocpp_result_artifact_meta_count(result, index) })
                        .map(|meta| {
                            let (mut key, mut value) = (null(), null());
                            check(api, "audiocpp_result_artifact_meta", unsafe {
                                api.audiocpp_result_artifact_meta(
                                    result, index, meta, &mut key, &mut value,
                                )
                            })?;
                            Ok(unsafe { (native_string(key), native_string(value)) })
                        })
                        .collect::<Result<_>>()?;
                Ok(unsafe {
                    OutputArtifact {
                        kind,
                        id: native_string(id),
                        payload: self.borrow_buffer(payload.cast(), bytes)?,
                        metadata,
                    }
                })
            })
            .collect()
    }

    /// The pointer and dimensions must come from a successful access on this result.
    unsafe fn audio_view(
        &self,
        samples: *const f32,
        frames: usize,
        sample_rate: i32,
        channels: i32,
    ) -> Result<Audio<'_>> {
        let count = usize::try_from(channels)
            .ok()
            .filter(|&n| n != 0)
            .and_then(|channels| frames.checked_mul(channels))
            .ok_or(Error::Invalid("audio.cpp result PCM shape"))?;
        Ok(Audio {
            samples: unsafe { self.borrow_buffer(samples, count)? },
            sample_rate,
            channels,
        })
    }

    /// A nonempty native buffer must remain live for this result's borrow.
    unsafe fn borrow_buffer<T>(&self, pointer: *const T, len: usize) -> Result<&[T]> {
        if len == 0 {
            return Ok(&[]);
        }
        if pointer.is_null() || len > isize::MAX as usize / size_of::<T>() {
            return Err(Error::Invalid("audio.cpp result buffer"));
        }
        Ok(unsafe { slice::from_raw_parts(pointer, len) })
    }
}
