from fastapi import APIRouter, BackgroundTasks, Depends, Header, Query
from fastapi.responses import FileResponse, StreamingResponse
from sqlmodel import Session

from app.api.videos import iter_file_range, range_stream_response
from app.db.session import get_session
from app.errors import ApiError
from app.schemas.api import ErrorResponse, GenerateAccepted, GenerateRequest, GeneratedVideo, UploadAccepted
from app.services import generate_service
from app.worker import tasks
from app.worker.queue import enqueue

router = APIRouter(tags=["generate"])

ERRORS = {404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}}


@router.post(
    "/generate",
    status_code=202,
    response_model=GenerateAccepted,
    responses={422: {"model": ErrorResponse}},
)
def start_generation(
    req: GenerateRequest,
    background: BackgroundTasks,
    session: Session = Depends(get_session),
) -> GenerateAccepted:
    accepted = generate_service.create_generation(req.prompt, req.negative_prompt, req.seed, session)
    enqueue(background, tasks.generate_video, accepted.gen_id, accepted.job_id)
    return accepted


@router.get("/generate", response_model=list[GeneratedVideo])
def list_generations() -> list[GeneratedVideo]:
    return generate_service.list_generated()


@router.get("/generate/{gen_id}", response_model=GeneratedVideo, responses=ERRORS)
def get_generation(gen_id: str) -> GeneratedVideo:
    return generate_service.get_generated(gen_id)


@router.get(
    "/generate/{gen_id}/video",
    responses={206: {"content": {"video/mp4": {}}}, 404: {"model": ErrorResponse}, 416: {"model": ErrorResponse}},
    response_class=StreamingResponse,
)
def stream_generated_video(
    gen_id: str,
    download: bool = Query(default=False),
    range: str | None = Header(default=None),
):
    generate_service.get_generated(gen_id)
    path = generate_service.video_file_path(gen_id)
    if not path.exists():
        raise ApiError(404, "not_found", "The generated video file is not ready yet.")
    size = path.stat().st_size
    filename = f"{gen_id}_wan21.mp4" if download else None
    return range_stream_response(
        size,
        range,
        lambda s, e: iter_file_range(path, s, e),
        download_name=filename,
    )


@router.get(
    "/generate/{gen_id}/thumbnail",
    responses={200: {"content": {"image/jpeg": {}}}, 404: {"model": ErrorResponse}},
    response_class=FileResponse,
)
def generated_thumbnail(gen_id: str):
    generate_service.get_generated(gen_id)
    path = generate_service.thumb_file_path(gen_id)
    if not path.exists():
        raise ApiError(404, "not_found", "No preview image is available yet.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@router.post("/generate/{gen_id}/save", status_code=202, response_model=UploadAccepted, responses=ERRORS)
def save_to_library(
    gen_id: str,
    background: BackgroundTasks,
    session: Session = Depends(get_session),
) -> UploadAccepted:
    return generate_service.save_generated_to_library(gen_id, background, session)


@router.delete("/generate/{gen_id}", status_code=204, responses=ERRORS)
def remove_generation(gen_id: str) -> None:
    generate_service.delete_generated(gen_id)
