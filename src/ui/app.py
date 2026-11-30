"""Streamlit interactive web UI for privacy-first local photo/video PII redaction."""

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

ALL_TARGETS: list[PIITarget] = [
    "face",
    "license_plate",
    "nik",
    "phone",
    "email",
    "bank_card",
]


def save_uploaded_bytes(filename: str, payload: bytes, upload_dir: Path) -> Path:
    """Persist uploaded media bytes safely using a sanitized basename and unique prefix."""
    safe_name = Path(filename).name.strip() or "upload.bin"
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / f"{uuid4().hex[:8]}_{safe_name}"
    target.write_bytes(payload)
    return target


def format_detection_label(det: DetectionBox) -> str:
    """Format a concise human-readable label for a detection toggle checkbox."""
    x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
    track_part = f" | track #{det.track_id}" if det.track_id is not None else ""
    manual_part = " [manual]" if det.is_manual else ""
    return (
        f"Frame {det.frame_idx} | {det.category}{manual_part} "
        f"({det.confidence:.0%}){track_part} — [{x1}, {y1}, {x2}, {y2}]"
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


def _render_sidebar(settings: AppSettings) -> tuple[str | None, RedactionConfig]:
    st.sidebar.header("Status Mesin Lokal")
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU Mode"
    ffmpeg_ok = shutil.which("ffmpeg") is not None

    st.sidebar.caption(f"Vision: `{settings.vision_device}` ({gpu_name})")
    st.sidebar.caption(f"OCR: `{settings.ocr_device.upper()}` (RapidOCR ONNX)")
    st.sidebar.caption(f"FFmpeg: {'Siap' if ffmpeg_ok else 'Tidak ditemukan'}")
    st.sidebar.divider()

    st.sidebar.header("Konfigurasi Redaksi")
    preset_options = ["Custom", *BUILTIN_PRESETS.keys()]
    selected_preset = st.sidebar.selectbox(
        "Preset Cepat",
        options=preset_options,
        index=1,
        format_func=lambda key: "Custom" if key == "Custom" else BUILTIN_PRESETS[key].name,
    )

    base_cfg = (
        BUILTIN_PRESETS[selected_preset].default_config
        if selected_preset != "Custom"
        else RedactionConfig()
    )

    blur_options: list[BlurType] = ["mosaic", "gaussian_blur", "solid_box"]
    blur_type = st.sidebar.selectbox(
        "Gaya Sensor",
        options=blur_options,
        index=blur_options.index(base_cfg.blur_type),
    )
    intensity = st.sidebar.slider("Intensitas Sensor", 4, 60, base_cfg.intensity)
    padding_ratio = st.sidebar.slider("Margin Padding", 0.0, 0.40, base_cfg.padding_ratio, 0.02)
    confidence = st.sidebar.slider(
        "Confidence Threshold", 0.15, 0.95, base_cfg.confidence_threshold, 0.05
    )

    default_targets = [t for t in base_cfg.targets if t in ALL_TARGETS]
    targets = st.sidebar.multiselect(
        "Target PII Aktif",
        options=ALL_TARGETS,
        default=default_targets or ["face", "nik", "phone"],
    )

    strip_exif = st.sidebar.checkbox("Strip Metadata / EXIF", value=base_cfg.strip_exif)
    preserve_audio = st.sidebar.checkbox("Pertahankan Audio Video", value=base_cfg.preserve_audio)

    with st.sidebar.expander("Pengaturan Video Tracker"):
        detect_interval = st.number_input(
            "Detection Interval (frame)", min_value=1, max_value=30,
            value=base_cfg.video_detect_interval,
        )
        ocr_interval = st.number_input(
            "OCR Keyframe Interval", min_value=1, max_value=60,
            value=base_cfg.ocr_keyframe_interval,
        )
        max_age = st.number_input(
            "Tracker Persistence (max_age)", min_value=0, max_value=30,
            value=base_cfg.tracker_max_age,
        )

    config = RedactionConfig(
        blur_type=blur_type,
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


def _render_job_review(
    job: StoredJob,
    orchestrator: RedactionOrchestrator,
) -> None:
    st.subheader(f"Hasil Redaksi — `{job.original_filename}`")
    col_before, col_after = st.columns(2)
    with col_before:
        st.caption("Original (Lokal)")
        if job.media_type == "image":
            st.image(job.input_path, use_container_width=True)
        else:
            st.video(job.input_path)

    with col_after:
        st.caption("Setelah Sensor")
        if job.output_path and Path(job.output_path).exists():
            if job.media_type == "image":
                st.image(job.output_path, use_container_width=True)
            else:
                st.video(job.output_path)

    if job.summary_by_category:
        st.markdown("#### Ringkasan Kategori PII")
        cols = st.columns(len(job.summary_by_category))
        for idx, (cat, stats) in enumerate(job.summary_by_category.items()):
            cols[idx].metric(
                label=cat.upper(),
                value=f"{stats.total_redacted}/{stats.total_detected} disensor",
                delta=f"{stats.total_overridden} override" if stats.total_overridden else None,
            )

    st.markdown("#### Review & Manual Override")
    if not job.detections:
        st.info("Tidak ada PII yang terdeteksi pada media ini.")
    else:
        max_items = 60
        visible_dets = job.detections[:max_items]
        if len(job.detections) > max_items:
            st.caption(f"Menampilkan {max_items} dari {len(job.detections)} deteksi.")

        active_flags: dict[str, bool] = {}
        for det in visible_dets:
            active_flags[det.id] = st.checkbox(
                format_detection_label(det),
                value=det.is_redacted,
                key=f"chk_{job.job_id}_{det.id}",
            )

        with st.expander("Tambah Kotak Sensor Manual"):
            c1, c2, c3, c4, c5 = st.columns(5)
            mx1 = c1.number_input("x1", min_value=0.0, value=0.0, key=f"mx1_{job.job_id}")
            my1 = c2.number_input("y1", min_value=0.0, value=0.0, key=f"my1_{job.job_id}")
            mx2 = c3.number_input("x2", min_value=0.0, value=0.0, key=f"mx2_{job.job_id}")
            my2 = c4.number_input("y2", min_value=0.0, value=0.0, key=f"my2_{job.job_id}")
            mf = c5.number_input("frame", min_value=0, value=0, key=f"mf_{job.job_id}")

        if st.button("Terapkan Override (Fast Re-render)", type="secondary"):
            manual_bbox = (mx1, my1, mx2, my2) if mx2 > mx1 and my2 > my1 else None
            override_req = build_override_request(
                visible_dets,
                active_flags,
                manual_bbox=manual_bbox,
                manual_frame_idx=int(mf),
            )
            if override_req.toggles or override_req.manual_boxes:
                orchestrator.apply_overrides_and_rerender(job.job_id, override_req)
                st.success("Override diterapkan!")
                st.rerun()
            else:
                st.info("Tidak ada perubahan override yang dipilih.")

    dl_col1, dl_col2 = st.columns(2)
    if job.output_path and Path(job.output_path).exists():
        out_file = Path(job.output_path)
        mime = "image/png" if job.media_type == "image" else "video/mp4"
        dl_col1.download_button(
            "Download Media Tersensor",
            data=out_file.read_bytes(),
            file_name=out_file.name,
            mime=mime,
            use_container_width=True,
        )
    dl_col2.download_button(
        "Download Audit Log JSON (Zero-PII)",
        data=build_audit_json_from_stored(job),
        file_name=f"{job.job_id}_audit.json",
        mime="application/json",
        use_container_width=True,
    )


def main() -> None:
    """Render the RedactLens Streamlit application."""
    st.set_page_config(
        page_title="RedactLens — Privacy-First Auto-Redaction",
        page_icon="🛡️",
        layout="wide",
    )
    st.title("🛡️ RedactLens — Privacy-First Auto-Redaction")
    st.caption("100% pemrosesan lokal (Vision + OCR PII + Video Tracking) tanpa upload ke cloud.")

    settings, repo, orchestrator = _get_runtime()
    _preset_id, config = _render_sidebar(settings)

    tab_redact, tab_history = st.tabs(["Redact Media", "Riwayat Job Lokal"])

    with tab_redact:
        supported_exts = sorted(
            ext.lstrip(".") for ext in (IMAGE_EXTENSIONS | {".mp4", ".mov", ".avi", ".mkv"})
        )
        uploaded = st.file_uploader("Upload Foto atau Video Pendek", type=supported_exts)
        if uploaded is not None and st.button("Jalankan Deteksi & Sensor", type="primary"):
            with st.spinner("Memproses media secara lokal..."):
                upload_dir = settings.temp_dir / "uploads"
                src_path = save_uploaded_bytes(uploaded.name, uploaded.getvalue(), upload_dir)
                is_image = src_path.suffix.lower() in IMAGE_EXTENSIONS
                out_ext = src_path.suffix if is_image else ".mp4"
                out_path = settings.output_dir / f"{src_path.stem}_safe{out_ext}"
                job_resp, _audit = orchestrator.redact_media(src_path, out_path, config)
                st.session_state["active_job_id"] = job_resp.job_id
            st.success(f"Selesai! Job ID: `{job_resp.job_id}`")

        active_job_id = st.session_state.get("active_job_id")
        if active_job_id:
            stored = repo.get_job(active_job_id)
            if stored is not None:
                _render_job_review(stored, orchestrator)

    with tab_history:
        jobs = repo.list_jobs()
        if not jobs:
            st.info("Belum ada riwayat pemrosesan di database lokal.")
        else:
            for item in jobs:
                c1, c2, c3, c4 = st.columns([3, 1.5, 1.2, 1.2])
                c1.write(f"**{item['original_filename']}** (`{item['id']}`)")
                c2.write(f"{item['media_type']} • {item['processing_time_ms']:.0f} ms")
                if c3.button("Buka", key=f"open_{item['id']}"):
                    st.session_state["active_job_id"] = item["id"]
                    st.rerun()
                if c4.button("Hapus", key=f"del_{item['id']}"):
                    repo.delete_job(item["id"])
                    if st.session_state.get("active_job_id") == item["id"]:
                        st.session_state.pop("active_job_id", None)
                    st.rerun()


if __name__ == "__main__":
    main()
