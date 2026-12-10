"""Streamlit studio workbench for privacy-first local photo and video redaction."""

import html
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st  # noqa: E402
import torch  # noqa: E402

from src.config import BUILTIN_PRESETS, AppSettings, get_settings  # noqa: E402
from src.detectors.face_detector import DEFAULT_FACE_WEIGHTS  # noqa: E402
from src.pipeline.orchestrator import (  # noqa: E402
    IMAGE_EXTENSIONS,
    RedactionOrchestrator,
    build_audit_report,
)
from src.schemas import (  # noqa: E402
    BlurType,
    DetectionBox,
    ManualBoxInput,
    ManualOverrideRequest,
    PIITarget,
    RedactionConfig,
    ToggleOverride,
)
from src.storage.repository import RedactionRepository, StoredJob  # noqa: E402
from src.ui.styles import STUDIO_CSS  # noqa: E402

ALL_TARGETS: list[PIITarget] = [
    "face",
    "license_plate",
    "nik",
    "phone",
    "email",
    "bank_card",
]

_BLUR_LABELS: dict[BlurType, str] = {
    "mosaic": "Mosaic",
    "gaussian_blur": "Gaussian blur",
    "solid_box": "Solid box",
}


def save_uploaded_bytes(filename: str, payload: bytes, upload_dir: Path) -> Path:
    """Persist uploaded media bytes safely using a sanitized basename and unique prefix."""
    safe_name = Path(filename).name.strip() or "upload.bin"
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / f"{uuid4().hex[:8]}_{safe_name}"
    target.write_bytes(payload)
    return target


def resolve_sample_path(sample_name: str, base_dir: Path | None = None) -> Path | None:
    """Resolve a built-in dummy sample path if it exists on disk."""
    root = base_dir if base_dir is not None else Path(_PROJECT_ROOT)
    candidate = root / "data" / "samples" / Path(sample_name).name
    return candidate if candidate.exists() else None


def filter_detections_by_category(
    detections: Sequence[DetectionBox],
    category: str,
) -> list[DetectionBox]:
    """Filter detection boxes by category name, or return all when 'All' is selected."""
    if category == "All":
        return list(detections)
    return [det for det in detections if det.category == category]


def group_detections_by_track(detections: Sequence[DetectionBox]) -> list[dict[str, object]]:
    """Aggregate video detections by track_id for single-click multi-frame overrides."""
    grouped: dict[int, list[DetectionBox]] = {}
    for det in detections:
        if det.track_id is None:
            continue
        grouped.setdefault(det.track_id, []).append(det)

    summaries: list[dict[str, object]] = []
    for track_id in sorted(grouped):
        items = grouped[track_id]
        avg_conf = sum(d.confidence for d in items) / float(len(items))
        summaries.append(
            {
                "track_id": track_id,
                "category": items[0].category,
                "count": len(items),
                "avg_confidence": avg_conf,
                "all_redacted": all(d.is_redacted for d in items),
                "items": items,
            }
        )
    return summaries


def build_track_override_request(
    detections: Sequence[DetectionBox],
    track_flags: dict[int, bool],
    *,
    manual_bbox: tuple[float, float, float, float] | None = None,
    manual_frame_idx: int = 0,
) -> ManualOverrideRequest:
    """Expand per-track UI toggles into per-detection ToggleOverride entries."""
    toggles = [
        ToggleOverride(detection_id=det.id, is_redacted=track_flags[det.track_id])
        for det in detections
        if det.track_id is not None
        and det.track_id in track_flags
        and track_flags[det.track_id] != det.is_redacted
    ]
    manual_boxes: list[ManualBoxInput] = []
    if manual_bbox is not None:
        manual_boxes.append(
            ManualBoxInput(
                frame_idx=manual_frame_idx,
                category="custom",
                bbox=manual_bbox,
            )
        )
    return ManualOverrideRequest(toggles=toggles, manual_boxes=manual_boxes)


def cleanup_job_files(stored: StoredJob, settings: AppSettings) -> None:
    """Safely remove generated output and temporary upload files for a deleted job."""
    temp_root = settings.temp_dir.resolve()
    out_root = settings.output_dir.resolve()

    if stored.output_path:
        out_path = Path(stored.output_path).resolve()
        if out_path.is_relative_to(out_root):
            out_path.unlink(missing_ok=True)

    if stored.input_path:
        in_path = Path(stored.input_path).resolve()
        if in_path.is_relative_to(temp_root):
            in_path.unlink(missing_ok=True)


def format_detection_label(det: DetectionBox) -> str:
    """Format a concise human-readable label for a detection toggle checkbox."""
    x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
    track_part = f" | track #{det.track_id}" if det.track_id is not None else ""
    manual_part = " [manual]" if det.is_manual else ""
    return (
        f"Frame {det.frame_idx} | {det.category}{manual_part} "
        f"({det.confidence:.0%}){track_part} [{x1}, {y1}, {x2}, {y2}]"
    )


def build_override_request(
    original: Sequence[DetectionBox],
    active_flags: dict[str, bool],
    *,
    manual_bbox: tuple[float, float, float, float] | None = None,
    manual_frame_idx: int = 0,
) -> ManualOverrideRequest:
    """Build a ManualOverrideRequest from UI checkbox states and optional manual box."""
    toggles = [
        ToggleOverride(detection_id=det.id, is_redacted=active_flags[det.id])
        for det in original
        if det.id in active_flags and active_flags[det.id] != det.is_redacted
    ]
    manual_boxes: list[ManualBoxInput] = []
    if manual_bbox is not None:
        manual_boxes.append(
            ManualBoxInput(
                frame_idx=manual_frame_idx,
                category="custom",
                bbox=manual_bbox,
            )
        )
    return ManualOverrideRequest(toggles=toggles, manual_boxes=manual_boxes)


def build_audit_json_from_stored(job: StoredJob) -> str:
    """Serialize a StoredJob into a Zero-PII AuditLogReport JSON string."""
    report = build_audit_report(
        job_id=job.job_id,
        filename=job.original_filename,
        width=job.width,
        height=job.height,
        config=job.config,
        detections=job.detections,
        processing_time_ms=job.processing_time_ms,
        media_type=job.media_type,
        total_frames=job.total_frames,
        fps=job.fps,
        audio_preserved=job.config.preserve_audio and job.media_type == "video",
    )
    return report.model_dump_json(indent=2)


@st.cache_resource
def _get_runtime() -> tuple[AppSettings, RedactionRepository, RedactionOrchestrator]:
    settings = get_settings()
    repo = RedactionRepository(settings.db_path)
    orchestrator = RedactionOrchestrator(
        settings=settings,
        repository=repo,
        allow_missing_weights=True,
    )
    return settings, repo, orchestrator


def _has_face_weights() -> bool:
    return any((Path(_PROJECT_ROOT) / p).exists() for p in DEFAULT_FACE_WEIGHTS)


def _render_header(settings: AppSettings) -> None:
    cuda_ok = torch.cuda.is_available()
    gpu_label = torch.cuda.get_device_name(0) if cuda_ok else "CPU fallback"
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    yunet_ok = _has_face_weights()

    gpu_dot = "rl-dot" if cuda_ok else "rl-dot rl-dot-muted"
    yunet_dot = "rl-dot" if yunet_ok else "rl-dot rl-dot-muted"
    ffmpeg_dot = "rl-dot" if ffmpeg_ok else "rl-dot rl-dot-muted"

    face_text = "Face model ready" if yunet_ok else "Face model missing"
    ffmpeg_text = "FFmpeg ready" if ffmpeg_ok else "FFmpeg missing"

    st.markdown(
        f"""
        <header class="rl-header">
          <div>
            <h1 class="rl-brand-title">RedactLens</h1>
            <p class="rl-brand-sub">
              Local visual and OCR PII redaction workbench. Zero cloud uploads.
            </p>
          </div>
          <div class="rl-status-strip">
            <span class="rl-pill"><span class="{gpu_dot}"></span>{html.escape(gpu_label)}</span>
            <span class="rl-pill">
              <span class="rl-dot"></span>OCR: {html.escape(settings.ocr_device.upper())}
            </span>
            <span class="rl-pill"><span class="{yunet_dot}"></span>{face_text}</span>
            <span class="rl-pill"><span class="{ffmpeg_dot}"></span>{ffmpeg_text}</span>
          </div>
        </header>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> tuple[str | None, RedactionConfig]:
    st.sidebar.subheader("Preset & policy")
    preset_options = ["Custom", *BUILTIN_PRESETS.keys()]
    selected_preset = st.sidebar.selectbox(
        "Preset configuration",
        options=preset_options,
        index=2 if "preset_dokumen" in BUILTIN_PRESETS else 1,
        format_func=lambda key: "Custom" if key == "Custom" else BUILTIN_PRESETS[key].name,
    )

    if selected_preset != "Custom":
        st.sidebar.caption(BUILTIN_PRESETS[selected_preset].description)

    base_cfg = (
        BUILTIN_PRESETS[selected_preset].default_config
        if selected_preset != "Custom"
        else RedactionConfig()
    )

    st.sidebar.divider()
    st.sidebar.subheader("Redaction style")
    blur_options: list[BlurType] = ["mosaic", "gaussian_blur", "solid_box"]
    blur_type = st.sidebar.segmented_control(
        "Overlay mode",
        options=blur_options,
        default=base_cfg.blur_type,
        format_func=lambda b: _BLUR_LABELS[b],
    )
    resolved_blur: BlurType = blur_type if blur_type is not None else base_cfg.blur_type

    intensity = st.sidebar.slider("Intensity", 4, 60, base_cfg.intensity)
    padding_ratio = st.sidebar.slider("Padding ratio", 0.0, 0.40, base_cfg.padding_ratio, 0.02)
    confidence = st.sidebar.slider(
        "Confidence threshold", 0.15, 0.95, base_cfg.confidence_threshold, 0.05
    )

    st.sidebar.divider()
    st.sidebar.subheader("Detection targets")
    default_targets = [t for t in base_cfg.targets if t in ALL_TARGETS]
    targets = st.sidebar.multiselect(
        "Active PII categories",
        options=ALL_TARGETS,
        default=default_targets or ["face", "nik", "phone"],
    )

    strip_exif = st.sidebar.toggle("Strip EXIF & metadata", value=base_cfg.strip_exif)
    preserve_audio = st.sidebar.toggle("Preserve video audio", value=base_cfg.preserve_audio)

    with st.sidebar.expander("Video tracker settings"):
        detect_interval = st.number_input(
            "Detection interval (frames)",
            min_value=1,
            max_value=30,
            value=base_cfg.video_detect_interval,
        )
        ocr_interval = st.number_input(
            "OCR keyframe interval",
            min_value=1,
            max_value=60,
            value=base_cfg.ocr_keyframe_interval,
        )
        max_age = st.number_input(
            "Tracker max age (frames)",
            min_value=0,
            max_value=30,
            value=base_cfg.tracker_max_age,
        )

    config = RedactionConfig(
        blur_type=resolved_blur,
        intensity=intensity,
        padding_ratio=padding_ratio,
        confidence_threshold=confidence,
        strip_exif=strip_exif,
        preserve_audio=preserve_audio,
        video_detect_interval=int(detect_interval),
        ocr_keyframe_interval=int(ocr_interval),
        tracker_max_age=int(max_age),
        targets=targets or ["face"],
    )
    return (None if selected_preset == "Custom" else selected_preset), config


def _render_empty_state() -> None:
    st.markdown(
        """
        <div class="rl-empty-grid">
          <div class="rl-empty-item">
            <h4>Visual detection</h4>
            <p>Detects faces and license plates locally using YuNet or FP16 YOLO on CUDA.</p>
          </div>
          <div class="rl-empty-item">
            <h4>Indonesian OCR PII</h4>
            <p>
              Screens NIK, mobile numbers, emails, and context-gated bank accounts
              without storing raw text.
            </p>
          </div>
          <div class="rl-empty-item">
            <h4>Clean media export</h4>
            <p>
              Strips EXIF and GPS tags, preserves video audio streams,
              and emits a Zero-PII audit report.
            </p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_job_review(
    job: StoredJob,
    orchestrator: RedactionOrchestrator,
) -> None:
    safe_name = html.escape(job.original_filename)
    exif_label = "Stripped" if job.config.strip_exif else "Retained"
    audio_label = (
        "Preserved"
        if (job.media_type == "video" and job.config.preserve_audio)
        else ("Muted" if job.media_type == "video" else "N/A")
    )
    st.markdown(
        f"""
        <div class="rl-meta-bar">
          <span>File: <strong>{safe_name}</strong></span>
          <span>Job: <strong class="rl-mono">{html.escape(job.job_id)}</strong></span>
          <span>Resolution: <strong class="rl-mono">{job.width}x{job.height}</strong></span>
          <span>Frames: <strong class="rl-mono">{job.total_frames}</strong></span>
          <span>Latency: <strong class="rl-mono">{job.processing_time_ms:.0f} ms</strong></span>
          <span>EXIF: <strong>{exif_label}</strong></span>
          <span>Audio: <strong>{audio_label}</strong></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stage_col, inspector_col = st.columns([2.05, 1.0], gap="medium")

    with stage_col:
        col_before, col_after = st.columns(2, gap="small")
        with col_before:
            st.caption("Original media")
            if job.media_type == "image":
                st.image(job.input_path, width="stretch")
            else:
                st.video(job.input_path)

        with col_after:
            st.caption("Redacted output")
            if job.output_path and Path(job.output_path).exists():
                if job.media_type == "image":
                    st.image(job.output_path, width="stretch")
                else:
                    st.video(job.output_path)

        dl_col1, dl_col2 = st.columns(2, gap="small")
        if job.output_path and Path(job.output_path).exists():
            out_file = Path(job.output_path)
            mime = "image/png" if job.media_type == "image" else "video/mp4"
            dl_col1.download_button(
                "Download redacted media",
                data=out_file.read_bytes(),
                file_name=out_file.name,
                mime=mime,
                width="stretch",
                type="primary",
            )
        dl_col2.download_button(
            "Download audit JSON",
            data=build_audit_json_from_stored(job),
            file_name=f"{job.job_id}_audit.json",
            mime="application/json",
            width="stretch",
        )

    with inspector_col:
        st.markdown("**Detection summary**")
        if job.summary_by_category:
            summary_rows = [
                {
                    "Category": cat,
                    "Redacted": f"{stats.total_redacted}/{stats.total_detected}",
                    "Overridden": stats.total_overridden,
                    "Confidence": f"{stats.avg_confidence:.0%}",
                }
                for cat, stats in job.summary_by_category.items()
            ]
            st.dataframe(summary_rows, hide_index=True, width="stretch")
        else:
            st.info("No PII regions detected with the current settings.")

        st.markdown("**Review & override**")
        present_categories = ["All", *sorted({d.category for d in job.detections})]
        selected_cat = st.segmented_control(
            "Filter detections",
            options=present_categories,
            default="All",
            label_visibility="collapsed",
        )
        filtered_dets = filter_detections_by_category(
            job.detections,
            selected_cat or "All",
        )

        max_items = 60
        visible_dets = filtered_dets[:max_items]
        has_tracks = job.media_type == "video" and any(
            det.track_id is not None for det in filtered_dets
        )
        override_mode = "Per frame"
        if has_tracks:
            override_mode = (
                st.segmented_control(
                    "Override granularity",
                    options=["By track", "Per frame"],
                    default="By track",
                    label_visibility="collapsed",
                )
                or "By track"
            )

        active_flags: dict[str, bool] = {}
        track_flags: dict[int, bool] = {}
        if override_mode == "By track" and has_tracks:
            track_groups = group_detections_by_track(filtered_dets)
            with st.container(height=260, border=True):
                for grp in track_groups:
                    tid = int(grp["track_id"])  # type: ignore[arg-type]
                    label = (
                        f"Track #{tid} | {grp['category']} "
                        f"({grp['count']} frames, {grp['avg_confidence']:.0%})"
                    )
                    track_flags[tid] = st.checkbox(
                        label,
                        value=bool(grp["all_redacted"]),
                        key=f"trk_{job.job_id}_{tid}",
                    )
        elif visible_dets:
            if len(filtered_dets) > max_items:
                st.caption(f"Showing first {max_items} of {len(filtered_dets)} matching items.")
            with st.container(height=260, border=True):
                for det in visible_dets:
                    active_flags[det.id] = st.checkbox(
                        format_detection_label(det),
                        value=det.is_redacted,
                        key=f"chk_{job.job_id}_{det.id}",
                    )

        with st.expander("Add manual redaction box"):
            r1_c1, r1_c2 = st.columns(2)
            mx1 = r1_c1.number_input("x1", min_value=0.0, value=0.0, key=f"mx1_{job.job_id}")
            my1 = r1_c2.number_input("y1", min_value=0.0, value=0.0, key=f"my1_{job.job_id}")
            r2_c1, r2_c2 = st.columns(2)
            mx2 = r2_c1.number_input("x2", min_value=0.0, value=0.0, key=f"mx2_{job.job_id}")
            my2 = r2_c2.number_input("y2", min_value=0.0, value=0.0, key=f"my2_{job.job_id}")
            mf = st.number_input("Frame index", min_value=0, value=0, key=f"mf_{job.job_id}")

        if st.button("Apply overrides", width="stretch"):
            manual_bbox = (mx1, my1, mx2, my2) if mx2 > mx1 and my2 > my1 else None
            if override_mode == "By track" and has_tracks:
                override_req = build_track_override_request(
                    filtered_dets,
                    track_flags,
                    manual_bbox=manual_bbox,
                    manual_frame_idx=int(mf),
                )
            else:
                override_req = build_override_request(
                    visible_dets,
                    active_flags,
                    manual_bbox=manual_bbox,
                    manual_frame_idx=int(mf),
                )
            if override_req.toggles or override_req.manual_boxes:
                orchestrator.apply_overrides_and_rerender(job.job_id, override_req)
                st.rerun()
            else:
                st.info("No override changes selected.")


def _run_redaction_for_path(
    src_path: Path,
    preset_id: str | None,
    config: RedactionConfig,
    settings: AppSettings,
    orchestrator: RedactionOrchestrator,
) -> None:
    _ = preset_id
    is_image = src_path.suffix.lower() in IMAGE_EXTENSIONS
    out_ext = src_path.suffix if is_image else ".mp4"
    out_path = settings.output_dir / f"{src_path.stem}_safe{out_ext}"

    if is_image:
        job_resp, _audit = orchestrator.redact_media(src_path, out_path, config)
    else:
        progress_bar = st.progress(0.0, text="Processing video frames locally...")
        try:
            job_resp, _audit = orchestrator.redact_media(
                src_path,
                out_path,
                config,
                progress_callback=lambda cur, tot: progress_bar.progress(
                    min(1.0, cur / max(1, tot)),
                    text=f"Processing frame {cur}/{tot}...",
                ),
            )
        finally:
            progress_bar.empty()
    st.session_state["active_job_id"] = job_resp.job_id


def _render_workspace_tab(
    settings: AppSettings,
    repo: RedactionRepository,
    orchestrator: RedactionOrchestrator,
    preset_id: str | None,
    config: RedactionConfig,
) -> None:
    supported_exts = sorted(
        ext.lstrip(".") for ext in (IMAGE_EXTENSIONS | {".mp4", ".mov", ".avi", ".mkv"})
    )

    up_col, sample_col = st.columns([2.2, 1.0], gap="medium")
    with up_col:
        uploaded = st.file_uploader(
            "Upload photo or short video",
            type=supported_exts,
            label_visibility="collapsed",
        )
    with sample_col:
        doc_sample = resolve_sample_path("dummy_dokumen.png")
        vid_sample = resolve_sample_path("dummy_video.mp4")
        if doc_sample and st.button("Load sample document", width="stretch"):
            with st.spinner("Redacting sample document locally..."):
                _run_redaction_for_path(doc_sample, preset_id, config, settings, orchestrator)
            st.rerun()
        if vid_sample and st.button("Load sample video", width="stretch"):
            with st.spinner("Redacting sample video locally..."):
                _run_redaction_for_path(vid_sample, preset_id, config, settings, orchestrator)
            st.rerun()

    if uploaded is not None and st.button("Redact media", type="primary"):
        with st.spinner("Running local detection and sanitization..."):
            upload_dir = settings.temp_dir / "uploads"
            src_path = save_uploaded_bytes(uploaded.name, uploaded.getvalue(), upload_dir)
            _run_redaction_for_path(src_path, preset_id, config, settings, orchestrator)
        st.rerun()

    active_job_id = st.session_state.get("active_job_id")
    if active_job_id:
        stored = repo.get_job(active_job_id)
        if stored is not None:
            _render_job_review(stored, orchestrator)
            return

    _render_empty_state()


def _render_history_tab(repo: RedactionRepository, settings: AppSettings) -> None:
    jobs = repo.list_jobs()
    if not jobs:
        st.info("No local processing history yet. Run a redaction job in the Workspace tab.")
        return

    for item in jobs:
        col_name, col_meta, col_open, col_del = st.columns([3.0, 1.8, 0.9, 0.9])
        col_name.markdown(f"**{item['original_filename']}** `{item['id']}`")
        col_meta.caption(f"{item['media_type']} | {item['processing_time_ms']:.0f} ms")
        if col_open.button("Open", key=f"open_{item['id']}", width="stretch"):
            st.session_state["active_job_id"] = item["id"]
            st.rerun()
        if col_del.button("Delete", key=f"del_{item['id']}", width="stretch"):
            stored = repo.get_job(item["id"])
            if stored is not None:
                cleanup_job_files(stored, settings)
            repo.delete_job(item["id"])
            if st.session_state.get("active_job_id") == item["id"]:
                st.session_state.pop("active_job_id", None)
            st.rerun()


def main() -> None:
    """Render the RedactLens studio workbench."""
    st.set_page_config(
        page_title="RedactLens — Local PII Redaction",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(STUDIO_CSS, unsafe_allow_html=True)

    settings, repo, orchestrator = _get_runtime()
    _render_header(settings)
    preset_id, config = _render_sidebar()

    tab_workspace, tab_history = st.tabs(["Workspace", "Job history"])
    with tab_workspace:
        _render_workspace_tab(settings, repo, orchestrator, preset_id, config)
    with tab_history:
        _render_history_tab(repo, settings)


if __name__ == "__main__":
    main()
