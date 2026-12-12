//! FFmpeg-based MP4 demuxer for CCExtractor
//!
//! Uses rsmpeg (Rust FFmpeg bindings) to open MP4 files and extract subtitle
//! tracks, delegating actual caption processing to existing C functions
//! through the mp4_rust_bridge.
//!
//! # Supported track types
//! - H.264 video (SEI-embedded CEA-608/708 in NAL units)
//! - HEVC video (SEI-embedded CEA-608/708 in NAL units)
//! - `c608` subtitle (CEA-608, either cdat/cdt2-wrapped or bare cc_data triplets)
//! - `c708` subtitle (CEA-708 via ccdp)
//! - `tx3g` / `mov_text` timed-text subtitles
//!
//! - `dvdsub` (DVD bitmap subtitles) via OCR through vobsub_decoder
//!
//! HLS (`.m3u8`) and DASH (`.mpd`) inputs, local or over HTTP(S), go through
//! the same code: FFmpeg's own demuxers fetch the playlist and segments. Only
//! one stream is read from them (see `select_streaming_track`), plus WebVTT
//! subtitle renditions, which are handled like tx3g.

use super::mprint::mprint_arguments;

#[cfg(feature = "enable_mp4_ffmpeg")]
use rsmpeg::avformat::AVFormatContextInput;
#[cfg(feature = "enable_mp4_ffmpeg")]
use rsmpeg::ffi;

use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_uint};

use crate::bindings::{cc_subtitle, encoder_ctx, lib_cc_decode, lib_ccx_ctx};

// C bridge functions from mp4_rust_bridge.c
extern "C" {
    fn ccx_mp4_process_nal_sample(
        ctx: *mut lib_ccx_ctx,
        timescale: c_uint,
        nal_unit_size: u8,
        is_hevc: c_int,
        data: *mut u8,
        data_length: c_uint,
        dts: i64,
        cts_offset: c_int,
        sub: *mut cc_subtitle,
    ) -> c_int;

    fn ccx_mp4_process_cc_packet(
        ctx: *mut lib_ccx_ctx,
        sub_type_c608: c_int,
        data: *mut u8,
        data_length: c_uint,
        dts: i64,
        cts_offset: c_int,
        timescale: c_uint,
        sub: *mut cc_subtitle,
    ) -> c_int;

    fn ccx_mp4_process_tx3g_packet(
        ctx: *mut lib_ccx_ctx,
        data: *mut u8,
        data_length: c_uint,
        start_ms: i64,
        sub: *mut cc_subtitle,
    ) -> c_int;

    fn ccx_mp4_flush_tx3g(ctx: *mut lib_ccx_ctx, sub: *mut cc_subtitle, end_ms: i64);

    fn ccx_mp4_report_progress(ctx: *mut lib_ccx_ctx, cur: c_uint, total: c_uint);

    fn ccx_mp4_vobsub_init() -> *mut std::ffi::c_void;
    fn ccx_mp4_vobsub_process(
        vob_ctx: *mut std::ffi::c_void,
        ctx: *mut lib_ccx_ctx,
        data: *mut u8,
        data_length: c_uint,
        start_ms: i64,
        end_ms: i64,
        sub: *mut cc_subtitle,
    ) -> c_int;
    fn ccx_mp4_vobsub_free(vob_ctx: *mut std::ffi::c_void);

    fn update_decoder_list(ctx: *mut lib_ccx_ctx) -> *mut lib_cc_decode;
    fn update_encoder_list(ctx: *mut lib_ccx_ctx) -> *mut encoder_ctx;

    fn mprint(fmt: *const c_char, ...);

    fn encode_sub(enc_ctx: *mut encoder_ctx, sub: *mut cc_subtitle) -> c_int;
}

#[cfg(feature = "enable_mp4_ffmpeg")]
unsafe fn mprint_text(message: *const c_char) {
    let (format, message) = mprint_arguments(message);
    mprint(format, message);
}

/// Track types we can extract captions from
#[derive(Debug, Clone, Copy, PartialEq)]
enum TrackType {
    AvcH264,
    HevcH265,
    Cea608,
    Cea708,
    Tx3g,
    DvdSub,
    WebVtt,
}

/// Information about a track we want to process
#[derive(Debug)]
struct TrackInfo {
    stream_index: usize,
    track_type: TrackType,
    timescale: u32,
    /// Video packets carry start codes (MPEG-TS segments) instead of length prefixes.
    annex_b: bool,
}

/// FourCC constants for codec identification
const FOURCC_C608: u32 = fourcc(b"c608");
const FOURCC_C708: u32 = fourcc(b"c708");
const FOURCC_TX3G: u32 = fourcc(b"tx3g");

const fn fourcc(s: &[u8; 4]) -> u32 {
    ((s[0] as u32) << 24) | ((s[1] as u32) << 16) | ((s[2] as u32) << 8) | (s[3] as u32)
}

/// AV_NOPTS_VALUE equivalent (INT64_MIN)
const AV_NOPTS_VALUE: i64 = i64::MIN;

/// Get the NAL unit size from an AVC/HEVC extradata.
#[cfg(feature = "enable_mp4_ffmpeg")]
fn get_nal_unit_size_from_extradata(extradata: &[u8], is_hevc: bool) -> u8 {
    if is_hevc {
        // HEVCDecoderConfigurationRecord: byte 21 has lengthSizeMinusOne in bits [0:1]
        if extradata.len() >= 23 {
            (extradata[21] & 0x03) + 1
        } else {
            4
        }
    } else {
        // AVCDecoderConfigurationRecord: byte 4 has lengthSizeMinusOne in bits [0:1]
        if extradata.len() >= 7 {
            (extradata[4] & 0x03) + 1
        } else {
            4
        }
    }
}

/// Main MP4 processing function using FFmpeg via rsmpeg
///
/// # Safety
/// ctx and sub must be valid pointers
#[cfg(feature = "enable_mp4_ffmpeg")]
pub unsafe fn processmp4_rust(ctx: *mut lib_ccx_ctx, path: &CStr, sub: *mut cc_subtitle) -> c_int {
    let path_str = path.to_bytes();
    let path_display = String::from_utf8_lossy(path_str);

    let open_msg = format!("Opening '{}' with FFmpeg: \0", path_display);
    mprint_text(open_msg.as_ptr() as *const c_char);

    // HLS/DASH: open without probing, so the streams can be chosen first
    // (see select_streaming_track); probing would fetch every variant.
    let probe_later = crate::demuxer::demux::is_hls_or_dash(&path_display);
    let opened = if probe_later {
        // FFmpeg's DASH demuxer can't resolve segments of a relative local
        // path like "dir/manifest.mpd", so give it an absolute one.
        let absolute = (!path_display.contains("://"))
            .then(|| std::path::absolute(&*path_display).ok())
            .flatten()
            .and_then(|p| std::ffi::CString::new(p.to_string_lossy().into_owned()).ok());
        open_input_unprobed(absolute.as_deref().unwrap_or(path))
    } else {
        AVFormatContextInput::open(path, None, &mut None)
    };
    let fmt_ctx = match opened {
        Ok(ctx) => ctx,
        Err(e) => {
            let err_msg = format!("Failed to open input file with FFmpeg: {}\n\0", e);
            mprint_text(err_msg.as_ptr() as *const c_char);
            return -2;
        }
    };

    let ok_msg = b"ok\n\0";
    mprint_text(ok_msg.as_ptr() as *const c_char);

    // Set up encoder/decoder
    let dec_ctx = update_decoder_list(ctx);
    let enc_ctx = update_encoder_list(ctx);

    if !enc_ctx.is_null() && !dec_ctx.is_null() {
        (*enc_ctx).timing = (*dec_ctx).timing;
        crate::bindings::ccxr_dtvcc_set_encoder((*dec_ctx).dtvcc_rust, enc_ctx);
    }

    let format_name = CStr::from_ptr((*(*fmt_ctx.as_ptr()).iformat).name).to_bytes();
    let streaming = format_name == b"hls" || format_name == b"dash";

    // Enumerate tracks
    let mut tracks: Vec<TrackInfo> = Vec::new();
    let nb_streams = (*fmt_ctx.as_ptr()).nb_streams as usize;

    for i in 0..nb_streams {
        let stream = *(*fmt_ctx.as_ptr()).streams.add(i);
        let codecpar = (*stream).codecpar;
        if codecpar.is_null() {
            continue;
        }

        let codec_type = (*codecpar).codec_type;
        let codec_tag = (*codecpar).codec_tag;
        let codec_id = (*codecpar).codec_id;
        let time_base = (*stream).time_base;
        let timescale = if time_base.den > 0 {
            time_base.den as u32
        } else {
            90000
        };

        let track_type = if codec_type == ffi::AVMEDIA_TYPE_VIDEO {
            if codec_id == ffi::AV_CODEC_ID_H264 {
                Some(TrackType::AvcH264)
            } else if codec_id == ffi::AV_CODEC_ID_HEVC {
                Some(TrackType::HevcH265)
            } else {
                None
            }
        } else if codec_type == ffi::AVMEDIA_TYPE_SUBTITLE {
            if codec_tag == FOURCC_C608 || codec_id == ffi::AV_CODEC_ID_EIA_608 {
                Some(TrackType::Cea608)
            } else if codec_tag == FOURCC_C708 {
                Some(TrackType::Cea708)
            } else if codec_tag == FOURCC_TX3G || codec_id == ffi::AV_CODEC_ID_MOV_TEXT {
                Some(TrackType::Tx3g)
            } else if codec_id == ffi::AV_CODEC_ID_DVD_SUBTITLE {
                Some(TrackType::DvdSub)
            } else if streaming && codec_id == ffi::AV_CODEC_ID_WEBVTT {
                // Only the plain-text cues of HLS renditions; WebVTT inside MP4
                // (wvtt) comes boxed and isn't handled.
                Some(TrackType::WebVtt)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(tt) = track_type {
            let type_name = match tt {
                TrackType::AvcH264 => "AVC/H.264",
                TrackType::HevcH265 => "HEVC/H.265",
                TrackType::Cea608 => "CEA-608",
                TrackType::Cea708 => "CEA-708",
                TrackType::Tx3g => "tx3g",
                TrackType::DvdSub => "dvdsub",
                TrackType::WebVtt => "WebVTT",
            };
            let msg = format!(
                "Track {}, type={} timescale={}\n\0",
                i, type_name, timescale
            );
            mprint_text(msg.as_ptr() as *const c_char);

            let extradata = (*codecpar).extradata;
            // Only HLS/DASH: MP4 files keep the length-prefixed default.
            let annex_b = streaming
                && matches!(tt, TrackType::AvcH264 | TrackType::HevcH265)
                && (extradata.is_null()
                    || (*codecpar).extradata_size < 3
                    || (*extradata == 0 && *extradata.add(1) == 0));
            tracks.push(TrackInfo {
                stream_index: i,
                track_type: tt,
                timescale,
                annex_b,
            });
        }
    }

    if streaming {
        select_streaming_track(
            fmt_ctx.as_ptr() as *mut ffi::AVFormatContext,
            &mut tracks,
            (*ctx).mp4_cfg.mp4vidtrack() != 0,
        );
    }
    if probe_later
        && ffi::avformat_find_stream_info(fmt_ctx.as_ptr() as *mut _, std::ptr::null_mut()) < 0
    {
        let msg = b"Could not read stream info, continuing\n\0";
        mprint_text(msg.as_ptr() as *const c_char);
    }

    // Count track types
    let avc_count = tracks
        .iter()
        .filter(|t| t.track_type == TrackType::AvcH264)
        .count();
    let hevc_count = tracks
        .iter()
        .filter(|t| t.track_type == TrackType::HevcH265)
        .count();
    let cc_count = tracks
        .iter()
        .filter(|t| {
            matches!(
                t.track_type,
                TrackType::Cea608
                    | TrackType::Cea708
                    | TrackType::Tx3g
                    | TrackType::DvdSub
                    | TrackType::WebVtt
            )
        })
        .count();

    let summary = format!(
        "MP4 (FFmpeg): found {} tracks: {} avc, {} hevc, {} cc\n\0",
        tracks.len(),
        avc_count,
        hevc_count,
        cc_count
    );
    mprint_text(summary.as_ptr() as *const c_char);

    if tracks.is_empty() {
        let msg = b"No processable tracks found\n\0";
        mprint_text(msg.as_ptr() as *const c_char);
        return 0;
    }

    // Determine NAL unit sizes from extradata for video tracks
    let mut nal_sizes: Vec<(usize, u8)> = Vec::new();
    for track in &tracks {
        if track.annex_b {
            // Parameter sets come in-band; extradata, if any, isn't a config record.
            nal_sizes.push((track.stream_index, 4));
        } else if track.track_type == TrackType::AvcH264 || track.track_type == TrackType::HevcH265
        {
            let stream = *(*fmt_ctx.as_ptr()).streams.add(track.stream_index);
            let codecpar = (*stream).codecpar;
            let extradata = (*codecpar).extradata;
            let extradata_size = (*codecpar).extradata_size;
            let is_hevc = track.track_type == TrackType::HevcH265;

            let nal_unit_size = if !extradata.is_null() && extradata_size > 0 {
                let data = std::slice::from_raw_parts(extradata, extradata_size as usize);
                process_extradata_params(ctx, data, is_hevc, sub);
                get_nal_unit_size_from_extradata(data, is_hevc)
            } else {
                4
            };
            nal_sizes.push((track.stream_index, nal_unit_size));
        }
    }

    // Init vobsub decoder if we have dvdsub tracks
    let has_dvdsub = tracks.iter().any(|t| t.track_type == TrackType::DvdSub);
    let vob_ctx = if has_dvdsub {
        ccx_mp4_vobsub_init()
    } else {
        std::ptr::null_mut()
    };

    // Read packets and dispatch
    let mut mp4_ret: c_int = 0;
    let mut pkt: ffi::AVPacket = std::mem::zeroed();
    ffi::av_init_packet(&mut pkt);

    let mut packet_count: u32 = 0;
    let mut has_tx3g = false;
    let mut prev_tx3g_start_ms: i64 = -1;
    let mut prev_tx3g_end_ms: i64 = -1;
    let mut prev_dvdsub_pts: i64 = -1;
    let mut prev_dvdsub_data: Vec<u8> = Vec::new();
    // HLS repeats a WebVTT cue in every segment it overlaps.
    let mut recent_cues: Vec<(i64, i64, Vec<u8>)> = Vec::new();

    loop {
        let ret = ffi::av_read_frame(fmt_ctx.as_ptr() as *mut _, &mut pkt);
        if ret < 0 {
            break;
        }

        let stream_idx = pkt.stream_index as usize;

        if let Some(track) = tracks.iter().find(|t| t.stream_index == stream_idx) {
            let dts = if pkt.dts != AV_NOPTS_VALUE {
                pkt.dts
            } else {
                pkt.pts
            };
            let pts = if pkt.pts != AV_NOPTS_VALUE {
                pkt.pts
            } else {
                dts
            };
            let cts_offset = (pts - dts) as c_int;
            let timescale = track.timescale;

            match track.track_type {
                TrackType::AvcH264 | TrackType::HevcH265 => {
                    let nal_unit_size = nal_sizes
                        .iter()
                        .find(|(idx, _)| *idx == stream_idx)
                        .map(|(_, s)| *s)
                        .unwrap_or(4);
                    let is_hevc = (track.track_type == TrackType::HevcH265) as c_int;

                    if pkt.size > 0 && !pkt.data.is_null() && track.annex_b {
                        let data = std::slice::from_raw_parts(pkt.data, pkt.size as usize);
                        let mut sample = annex_b_to_length_prefixed(data);
                        ccx_mp4_process_nal_sample(
                            ctx,
                            timescale,
                            4,
                            is_hevc,
                            sample.as_mut_ptr(),
                            sample.len() as c_uint,
                            dts,
                            cts_offset,
                            sub,
                        );
                    } else if pkt.size > 0 && !pkt.data.is_null() {
                        ccx_mp4_process_nal_sample(
                            ctx,
                            timescale,
                            nal_unit_size,
                            is_hevc,
                            pkt.data,
                            pkt.size as c_uint,
                            dts,
                            cts_offset,
                            sub,
                        );
                    }
                }
                TrackType::Cea608 => {
                    if pkt.size > 0 && !pkt.data.is_null() {
                        let r = ccx_mp4_process_cc_packet(
                            ctx,
                            1,
                            pkt.data,
                            pkt.size as c_uint,
                            dts,
                            cts_offset,
                            timescale,
                            sub,
                        );
                        if r == 0 {
                            mp4_ret = 1;
                        }
                    }
                }
                TrackType::Cea708 => {
                    if pkt.size > 0 && !pkt.data.is_null() {
                        let r = ccx_mp4_process_cc_packet(
                            ctx,
                            0,
                            pkt.data,
                            pkt.size as c_uint,
                            dts,
                            cts_offset,
                            timescale,
                            sub,
                        );
                        if r == 0 {
                            mp4_ret = 1;
                        }
                    }
                }
                TrackType::Tx3g | TrackType::WebVtt => {
                    // A WebVTT cue becomes a tx3g sample: 16-bit length + text.
                    let mut cue = Vec::new();
                    if track.track_type == TrackType::WebVtt && pkt.size > 0 && !pkt.data.is_null()
                    {
                        let text = webvtt_cue_text(std::slice::from_raw_parts(
                            pkt.data,
                            pkt.size as usize,
                        ));
                        let text = &text.as_bytes()[..text.len().min(u16::MAX as usize)];
                        let key = (pts, pkt.duration, text.to_vec());
                        if recent_cues.contains(&key) {
                            ffi::av_packet_unref(&mut pkt);
                            continue;
                        }
                        if recent_cues.len() == 16 {
                            recent_cues.remove(0);
                        }
                        recent_cues.push(key);
                        cue.extend_from_slice(&(text.len() as u16).to_be_bytes());
                        cue.extend_from_slice(text);
                    }
                    let (data, size) = if cue.is_empty() {
                        (pkt.data, pkt.size)
                    } else {
                        (cue.as_mut_ptr(), cue.len() as c_int)
                    };
                    if size > 0 && !data.is_null() {
                        // Subtitle times are taken from the packet timestamps directly:
                        // the global timing pointer may already be past this subtitle
                        // because packets from every track are interleaved.
                        let start_ms = pts * 1000 / timescale as i64;
                        // Convert the end point in one step, as the GPAC path does;
                        // adding separately truncated start and duration can land
                        // 1 ms early.
                        let end_ms = if pkt.duration > 0 {
                            (pts + pkt.duration) * 1000 / timescale as i64
                        } else {
                            -1
                        };
                        if has_tx3g {
                            // Fall back to the new subtitle's start when the previous
                            // sample had no duration information.
                            let flush_end_ms = if prev_tx3g_end_ms >= 0 {
                                prev_tx3g_end_ms
                            } else {
                                start_ms
                            };
                            ccx_mp4_flush_tx3g(ctx, sub, flush_end_ms);
                        }
                        let r =
                            ccx_mp4_process_tx3g_packet(ctx, data, size as c_uint, start_ms, sub);
                        if r == 0 {
                            has_tx3g = true;
                            prev_tx3g_start_ms = start_ms;
                            prev_tx3g_end_ms = end_ms;
                            mp4_ret = 1;
                        }
                    }
                }
                TrackType::DvdSub => {
                    if pkt.size > 0 && !pkt.data.is_null() && !vob_ctx.is_null() {
                        let stream = *(*fmt_ctx.as_ptr()).streams.add(track.stream_index);
                        let tb = (*stream).time_base;
                        let cur_pts_ms = if pts != AV_NOPTS_VALUE && tb.den > 0 {
                            pts * 1000 * tb.num as i64 / tb.den as i64
                        } else {
                            0
                        };

                        // Flush previous dvdsub packet now that we know its end time
                        if !prev_dvdsub_data.is_empty() && prev_dvdsub_pts >= 0 {
                            let end_ms = cur_pts_ms;
                            ccx_mp4_vobsub_process(
                                vob_ctx,
                                ctx,
                                prev_dvdsub_data.as_mut_ptr(),
                                prev_dvdsub_data.len() as c_uint,
                                prev_dvdsub_pts,
                                end_ms,
                                sub,
                            );
                            mp4_ret = 1;
                        }

                        // Buffer current packet
                        let data_slice = std::slice::from_raw_parts(pkt.data, pkt.size as usize);
                        prev_dvdsub_data = data_slice.to_vec();
                        prev_dvdsub_pts = cur_pts_ms;
                    }
                }
            }
        }

        ffi::av_packet_unref(&mut pkt);

        packet_count += 1;
        if packet_count.is_multiple_of(100) {
            ccx_mp4_report_progress(ctx, packet_count, packet_count + 100);
        }
    }

    // Flush last tx3g subtitle
    if has_tx3g {
        let end_ms = if prev_tx3g_end_ms >= 0 {
            prev_tx3g_end_ms
        } else {
            // Match the 5 second default used for the other subtitle paths.
            prev_tx3g_start_ms + 5000
        };
        ccx_mp4_flush_tx3g(ctx, sub, end_ms);
    }

    // Flush last dvdsub packet (use 5s default duration)
    if !prev_dvdsub_data.is_empty() && prev_dvdsub_pts >= 0 && !vob_ctx.is_null() {
        let end_ms = prev_dvdsub_pts + 5000;
        ccx_mp4_vobsub_process(
            vob_ctx,
            ctx,
            prev_dvdsub_data.as_mut_ptr(),
            prev_dvdsub_data.len() as c_uint,
            prev_dvdsub_pts,
            end_ms,
            sub,
        );
    }

    // Free vobsub decoder
    if !vob_ctx.is_null() {
        ccx_mp4_vobsub_free(vob_ctx);
    }

    // End-of-stream: encode any caption that finished on the last processed
    // sample but hasn't been flushed by slice_header yet. GPAC's mp4.c does
    // the equivalent via encode_sub after its per-track loop returns.
    // Intentionally NOT calling process_hdcc here: the last IDR already
    // flushed has_ccdata_buffered through slice_header, and running
    // process_hdcc again would re-process any cc_data that arrived after
    // that IDR — which can include half-typed trailing characters the
    // source encoder never intended to display.
    let enc_ctx = update_encoder_list(ctx);
    if (*sub).got_output != 0 {
        encode_sub(enc_ctx, sub);
        (*sub).got_output = 0;
    }

    ccx_mp4_report_progress(ctx, 100, 100);

    let close_msg = b"\nClosing media: ok\n\0";
    mprint_text(close_msg.as_ptr() as *const c_char);

    if avc_count > 0 {
        let msg = format!("Found {} AVC track(s). \0", avc_count);
        mprint_text(msg.as_ptr() as *const c_char);
    } else {
        let msg = b"Found no AVC track(s). \0";
        mprint_text(msg.as_ptr() as *const c_char);
    }
    if hevc_count > 0 {
        let msg = format!("Found {} HEVC track(s). \0", hevc_count);
        mprint_text(msg.as_ptr() as *const c_char);
    }
    if cc_count > 0 {
        let msg = format!("Found {} CC track(s).\n\0", cc_count);
        mprint_text(msg.as_ptr() as *const c_char);
    } else {
        let msg = b"Found no dedicated CC track(s).\n\0";
        mprint_text(msg.as_ptr() as *const c_char);
    }

    (*ctx).freport.mp4_cc_track_cnt = cc_count as u32;

    mp4_ret
}

/// HLS and DASH expose every variant and rendition, and FFmpeg downloads every
/// stream that isn't discarded. Keep one: a subtitle rendition if there is one
/// (dedicated caption tracks win over video, as in MP4, unless `--mp4vidtrack`),
/// otherwise the lowest-bitrate video, since every variant carries the same
/// captions.
#[cfg(feature = "enable_mp4_ffmpeg")]
unsafe fn select_streaming_track(
    fmt_ctx: *mut ffi::AVFormatContext,
    tracks: &mut Vec<TrackInfo>,
    prefer_video: bool,
) {
    let stream = |i: usize| *(*fmt_ctx).streams.add(i);
    let is_video = |t: &TrackInfo| matches!(t.track_type, TrackType::AvcH264 | TrackType::HevcH265);
    let subtitles: Vec<usize> = tracks
        .iter()
        .filter(|t| !is_video(t))
        .map(|t| t.stream_index)
        .collect();
    let keep = if !subtitles.is_empty() && (!prefer_video || !tracks.iter().any(is_video)) {
        subtitles
            .iter()
            .copied()
            .find(|&i| (*stream(i)).disposition & ffi::AV_DISPOSITION_DEFAULT as c_int != 0)
            .or(subtitles.first().copied())
    } else {
        tracks
            .iter()
            .filter(|t| is_video(t))
            .min_by_key(|t| {
                let rate = ffi::av_dict_get(
                    (*stream(t.stream_index)).metadata,
                    b"variant_bitrate\0".as_ptr() as *const c_char,
                    std::ptr::null(),
                    0,
                );
                if rate.is_null() {
                    u64::MAX
                } else {
                    CStr::from_ptr((*rate).value)
                        .to_str()
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(u64::MAX)
                }
            })
            .map(|t| t.stream_index)
    };
    tracks.retain(|t| Some(t.stream_index) == keep);
    // FFmpeg's HLS demuxer starts subtitle renditions discarded; the kept
    // stream has to be enabled explicitly.
    for i in 0..(*fmt_ctx).nb_streams as usize {
        (*stream(i)).discard = if Some(i) == keep {
            ffi::AVDISCARD_DEFAULT
        } else {
            ffi::AVDISCARD_ALL
        };
    }
}

/// `AVFormatContextInput::open` without `avformat_find_stream_info`.
#[cfg(feature = "enable_mp4_ffmpeg")]
unsafe fn open_input_unprobed(path: &CStr) -> rsmpeg::error::Result<AVFormatContextInput> {
    let mut fmt_ctx = std::ptr::null_mut();
    let ret = ffi::avformat_open_input(
        &mut fmt_ctx,
        path.as_ptr(),
        std::ptr::null(),
        std::ptr::null_mut(),
    );
    if ret < 0 {
        return Err(rsmpeg::error::RsmpegError::OpenInputError(ret));
    }
    Ok(AVFormatContextInput::from_raw(
        std::ptr::NonNull::new(fmt_ctx).unwrap(),
    ))
}

/// Rewrite an Annex B sample (start codes, as in MPEG-TS) into 4-byte
/// length-prefixed NAL units.
fn annex_b_to_length_prefixed(data: &[u8]) -> Vec<u8> {
    // (first payload byte, first byte of the start code)
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            let code = if i > 0 && data[i - 1] == 0 { i - 1 } else { i };
            starts.push((i + 3, code));
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(data.len() + 4 * starts.len());
    for (k, &(begin, _)) in starts.iter().enumerate() {
        let end = starts.get(k + 1).map_or(data.len(), |&(_, code)| code);
        if end > begin {
            out.extend_from_slice(&((end - begin) as u32).to_be_bytes());
            out.extend_from_slice(&data[begin..end]);
        }
    }
    out
}

/// WebVTT cue payload to plain text: tags dropped, character references decoded.
fn webvtt_cue_text(payload: &[u8]) -> String {
    let mut text = String::new();
    let mut in_tag = false;
    for c in String::from_utf8_lossy(payload).chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => text.push(c),
            _ => {}
        }
    }
    // &amp; last, so "&amp;lt;" stays "&lt;".
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", "\u{a0}")
        .replace("&lrm;", "\u{200e}")
        .replace("&rlm;", "\u{200f}")
        .replace("&amp;", "&")
        .trim()
        .to_string()
}

/// Process SPS/PPS/VPS NAL units from extradata
#[cfg(feature = "enable_mp4_ffmpeg")]
unsafe fn process_extradata_params(
    ctx: *mut lib_ccx_ctx,
    extradata: &[u8],
    is_hevc: bool,
    sub: *mut cc_subtitle,
) {
    let dec_ctx = update_decoder_list(ctx);
    let enc_ctx = update_encoder_list(ctx);

    extern "C" {
        fn do_NAL(
            enc_ctx: *mut encoder_ctx,
            dec_ctx: *mut lib_cc_decode,
            nal_start: *mut u8,
            nal_length: i64,
            sub: *mut cc_subtitle,
        );
    }

    if is_hevc {
        if let Some(avc) = (*dec_ctx).avc_ctx.as_mut() {
            avc.is_hevc = 1;
        }
        // Parse HEVCDecoderConfigurationRecord
        if extradata.len() < 23 {
            return;
        }
        let num_arrays = extradata[22] as usize;
        let mut offset = 23;
        for _ in 0..num_arrays {
            if offset + 3 > extradata.len() {
                break;
            }
            let num_nalus =
                ((extradata[offset + 1] as usize) << 8) | (extradata[offset + 2] as usize);
            offset += 3;
            for _ in 0..num_nalus {
                if offset + 2 > extradata.len() {
                    break;
                }
                let nal_size =
                    ((extradata[offset] as usize) << 8) | (extradata[offset + 1] as usize);
                offset += 2;
                if offset + nal_size > extradata.len() {
                    break;
                }
                let mut nal_data = extradata[offset..offset + nal_size].to_vec();
                do_NAL(
                    enc_ctx,
                    dec_ctx,
                    nal_data.as_mut_ptr(),
                    nal_size as i64,
                    sub,
                );
                offset += nal_size;
            }
        }
    } else {
        // Parse AVCDecoderConfigurationRecord
        if extradata.len() < 7 {
            return;
        }
        let num_sps = (extradata[5] & 0x1F) as usize;
        let mut offset = 6;
        for _ in 0..num_sps {
            if offset + 2 > extradata.len() {
                break;
            }
            let sps_size = ((extradata[offset] as usize) << 8) | (extradata[offset + 1] as usize);
            offset += 2;
            if offset + sps_size > extradata.len() {
                break;
            }
            let mut sps_data = extradata[offset..offset + sps_size].to_vec();
            do_NAL(
                enc_ctx,
                dec_ctx,
                sps_data.as_mut_ptr(),
                sps_size as i64,
                sub,
            );
            offset += sps_size;
        }
        // PPS
        if offset >= extradata.len() {
            return;
        }
        let num_pps = extradata[offset] as usize;
        offset += 1;
        for _ in 0..num_pps {
            if offset + 2 > extradata.len() {
                break;
            }
            let pps_size = ((extradata[offset] as usize) << 8) | (extradata[offset + 1] as usize);
            offset += 2;
            if offset + pps_size > extradata.len() {
                break;
            }
            let mut pps_data = extradata[offset..offset + pps_size].to_vec();
            do_NAL(
                enc_ctx,
                dec_ctx,
                pps_data.as_mut_ptr(),
                pps_size as i64,
                sub,
            );
            offset += pps_size;
        }
    }
}

/// Dump chapters from MP4 file using FFmpeg
///
/// # Safety
/// ctx must be a valid pointer, path must be a valid C string
#[cfg(feature = "enable_mp4_ffmpeg")]
pub unsafe fn dumpchapters_rust(_ctx: *mut lib_ccx_ctx, path: &CStr) -> c_int {
    let path_str = path.to_bytes();
    let path_display = String::from_utf8_lossy(path_str);

    let open_msg = format!("Opening '{}': \0", path_display);
    mprint_text(open_msg.as_ptr() as *const c_char);

    let fmt_ctx = match AVFormatContextInput::open(path, None, &mut None) {
        Ok(ctx) => ctx,
        Err(_) => {
            let msg = b"failed to open\n\0";
            mprint_text(msg.as_ptr() as *const c_char);
            return 5;
        }
    };

    let ok_msg = b"ok\n\0";
    mprint_text(ok_msg.as_ptr() as *const c_char);

    let nb_chapters = (*fmt_ctx.as_ptr()).nb_chapters as usize;
    if nb_chapters == 0 {
        let msg = b"No chapters information found!\n\0";
        mprint_text(msg.as_ptr() as *const c_char);
        return 0;
    }

    let out_name = format!("{}.txt", path_display);
    let mut file = match std::fs::File::create(&out_name) {
        Ok(f) => f,
        Err(_) => return 5,
    };

    let writing_msg = format!("Writing chapters into {}\n\0", out_name);
    mprint_text(writing_msg.as_ptr() as *const c_char);

    use std::io::Write;
    for i in 0..nb_chapters {
        let chapter = *(*fmt_ctx.as_ptr()).chapters.add(i);
        let start = (*chapter).start;
        let time_base = (*chapter).time_base;

        let start_ms = (start as f64 * time_base.num as f64 / time_base.den as f64 * 1000.0) as u64;
        let h = start_ms / 3600000;
        let m = (start_ms / 60000) % 60;
        let s = (start_ms / 1000) % 60;
        let ms = start_ms % 1000;

        let title = if !(*chapter).metadata.is_null() {
            let key = std::ffi::CString::new("title").unwrap();
            let entry = ffi::av_dict_get((*chapter).metadata, key.as_ptr(), std::ptr::null(), 0);
            if !entry.is_null() && !(*entry).value.is_null() {
                CStr::from_ptr((*entry).value)
                    .to_string_lossy()
                    .into_owned()
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        if writeln!(
            file,
            "CHAPTER{:02}={:02}:{:02}:{:02}.{:03}",
            i + 1,
            h,
            m,
            s,
            ms
        )
        .is_err()
        {
            return 5;
        }
        if writeln!(file, "CHAPTER{:02}NAME={}", i + 1, title).is_err() {
            return 5;
        }
    }

    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annex_b_samples_become_length_prefixed() {
        let sample = [
            0, 0, 0, 1, 0x09, 0xf0, 0, 0, 1, 0x06, 0xaa, 0xbb, 0, 0, 0, 1, 0x65,
        ];
        assert_eq!(
            annex_b_to_length_prefixed(&sample),
            [0, 0, 0, 2, 0x09, 0xf0, 0, 0, 0, 3, 0x06, 0xaa, 0xbb, 0, 0, 0, 1, 0x65]
        );
        assert!(annex_b_to_length_prefixed(&[1, 2, 3]).is_empty());
    }

    #[test]
    fn webvtt_cues_lose_markup() {
        assert_eq!(
            webvtt_cue_text(b"<v Bob><i>Tom &amp; Jerry</i></v>\n&lt;3 &amp;lt;"),
            "Tom & Jerry\n<3 &lt;"
        );
    }
}
