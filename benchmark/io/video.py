"""Shared streaming RGB encoder and vision export settings."""

from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

VISION_VIDEO_CRF = 23
VISION_VIDEO_PRESET = "medium"


@contextmanager
def rgb_video(output_path: Path, *, width: int, height: int, fps: float = 20,
              encoder_threads: int = 4, buffered: bool = False,
              crf: int = 18, preset: str = "veryfast"):
    """Stream RGB frames, optionally overlapping drawing with one pending write.

    Buffered writes snapshot the frame before returning. Live capture keeps
    synchronous writes by default; both modes finish or raise before closing.
    """
    import av
    import numpy as np

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    try:
        with av.open(output_path, "w", options={"movflags": "+faststart"}) as output:
            stream = output.add_stream("libx264", Fraction(fps).limit_denominator(),
                                       options={"crf": str(crf), "preset": preset})
            stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
            stream.codec_context.thread_count = encoder_threads
            reformatter = av.video.reformatter.VideoReformatter()

            def record_frame(frame):
                nonlocal count
                frame = np.ascontiguousarray(frame, dtype=np.uint8)
                if frame.shape != (height, width, 3):
                    raise ValueError(f"Unexpected RGB frame shape: {frame.shape}; expected {(height, width, 3)}")
                image = av.VideoFrame.from_ndarray(frame, format="rgb24")
                image = reformatter.reformat(image, format="yuv420p", interpolation="BICUBIC")
                output.mux(stream.encode(image))
                count += 1

            if buffered:
                with ThreadPoolExecutor(max_workers=1) as writer:
                    pending = None

                    def enqueue(frame):
                        nonlocal pending
                        if pending is not None:
                            pending.result()
                        # The caller may immediately draw into this array again.
                        snapshot = np.array(frame, dtype=np.uint8, copy=True, order="C")
                        pending = writer.submit(record_frame, snapshot)

                    yield enqueue
                    if pending is not None:
                        pending.result()
            else:
                yield record_frame
            if not count:
                raise ValueError("No RGB frames to encode")
            output.mux(stream.encode())
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
    print(f"[VIDEO] {count} frames at {fps} fps: {output_path}")
