"""
cli.py — Local hybrid voice pipeline entrypoint.

Stack: Silero VAD (CPU) -> Moonshine STT (GPU) -> Groq LLM (cloud) -> Kokoro TTS (GPU)

Usage:
    .venv\\Scripts\\python.exe cli.py
"""

import argparse
import asyncio
import os
import sys
import threading

import numpy as np
import pyaudio
from dotenv import load_dotenv

from config import AppConfig
from core.orchestrator import PipelineOrchestrator

load_dotenv()


def _env_device_index(var_name: str) -> int | None:
    value = os.environ.get(var_name, "").strip()
    return int(value) if value else None


def start_audio_threads(orchestrator: PipelineOrchestrator, config: AppConfig, loop: asyncio.AbstractEventLoop):
    p = pyaudio.PyAudio()

    input_device = _env_device_index("AUDIO_INPUT_DEVICE")
    output_device = _env_device_index("AUDIO_OUTPUT_DEVICE")

    if input_device is not None:
        print(f"Using input device #{input_device}: {p.get_device_info_by_index(input_device)['name']}")
    if output_device is not None:
        print(f"Using output device #{output_device}: {p.get_device_info_by_index(output_device)['name']}")

    mic = p.open(
        format=pyaudio.paInt16,
        channels=config.audio.channels,
        rate=config.audio.sample_rate,
        input=True,
        input_device_index=input_device,
        frames_per_buffer=config.audio.chunk_samples,
    )

    # Kokoro yields whole-sentence-sized audio chunks (multiple seconds).
    # Writing one in a single speaker.write() call would block until it
    # fully plays, making barge-in unable to cut it off mid-sentence. Write
    # in small slices AND cap frames_per_buffer to match — without an
    # explicit small buffer, PortAudio's default internal buffer is large
    # enough that consecutive write() calls return almost immediately
    # (they're just filling the buffer, not pacing to real time), so several
    # seconds of audio can get handed to the driver before any interrupt
    # check has a chance to matter. Once audio's in the driver's buffer,
    # nothing in Python can pull it back.
    write_block_samples = max(1, int(0.02 * config.audio.tts_sample_rate))  # ~20ms

    speaker = p.open(
        format=pyaudio.paFloat32,
        channels=config.audio.channels,
        rate=config.audio.tts_sample_rate,
        output=True,
        output_device_index=output_device,
        frames_per_buffer=write_block_samples,
    )

    stop_event = threading.Event()

    def mic_thread():
        while not stop_event.is_set():
            raw = mic.read(config.audio.chunk_samples, exception_on_overflow=False)
            chunk = np.frombuffer(raw, dtype=np.int16)
            asyncio.run_coroutine_threadsafe(orchestrator.push_chunk(chunk), loop)

    def speaker_thread():
        while not stop_event.is_set():
            future = asyncio.run_coroutine_threadsafe(orchestrator.speaker_queue.get(), loop)
            audio_chunk = future.result().astype(np.float32)

            interrupted = False
            for start in range(0, len(audio_chunk), write_block_samples):
                if orchestrator.interrupt_speaker.is_set():
                    interrupted = True
                    break
                block = audio_chunk[start : start + write_block_samples]
                speaker.write(block.tobytes())

            if interrupted:
                # Belt and suspenders: stop/restart forces PortAudio to drop
                # whatever's still sitting in its own internal buffer beyond
                # what frames_per_buffer bounds from the Python side.
                speaker.stop_stream()
                speaker.start_stream()

            # Report the chunk as done (played or cut off) so call mode can
            # tell when the agent has actually stopped talking.
            loop.call_soon_threadsafe(orchestrator.chunk_played)

    t1 = threading.Thread(target=mic_thread, daemon=True)
    t2 = threading.Thread(target=speaker_thread, daemon=True)
    t1.start()
    t2.start()

    def cleanup():
        stop_event.set()
        mic.close()
        speaker.close()
        p.terminate()

    return cleanup


def run_note(transcript_path: str | None) -> None:
    """Print a four-field note from a transcript file. No microphone."""
    if transcript_path is None:
        print("usage: cli.py --mode note --transcript PATH", file=sys.stderr)
        raise SystemExit(2)
    from note.field_note import build_note, propose_labeled_lines

    with open(transcript_path, encoding="utf-8") as handle:
        text = handle.read()
    proposals = propose_labeled_lines(text)
    for field in build_note(text, proposals):
        if field.value is None:
            print(f"{field.name} UNKNOWN")
        else:
            print(f"{field.name} {field.value} [{field.span}]")


async def main(args: argparse.Namespace):
    if args.mode == "note":
        run_note(args.transcript)
        return

    config = AppConfig()
    config.audio.phone_mode = args.phone
    if args.mode == "call":
        config.call.api_latency_s = args.api_latency
        config.call.api_failure_rate = args.api_failure_rate
        config.call.api_down = args.api_down
    orchestrator = PipelineOrchestrator(config)
    loop = asyncio.get_running_loop()

    cleanup = start_audio_threads(orchestrator, config, loop)

    controller = None
    if args.mode == "call":
        from call.claims_api import MockClaimsAPI
        from call.controller import CallController
        from call.recorder import CallRecorder

        recorder = CallRecorder(config.call.calls_dir, config.call.handoffs_dir)
        controller = CallController(orchestrator, orchestrator.llm,
                                    MockClaimsAPI(config.call), recorder, config)
        print("Preparing call phrases...")
        await controller.prepare()
        print(f"\nCall agent ready. Trace {recorder.trace_id} -> {recorder.path}")
        controller.start()
    else:
        print("\nVoice pipeline ready. Speak!")
    print("Press Ctrl+C to stop.\n")

    loop_task = asyncio.create_task(orchestrator.run_loop())
    try:
        if controller is not None:
            await controller.done.wait()
            print("\nCall ended.")
        else:
            await loop_task
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        loop_task.cancel()
        cleanup()
        print("\nShutting down...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orpheus local voice pipeline")
    parser.add_argument("--mode", choices=["chat", "call", "note"], default="chat",
                        help="chat: open-ended assistant (default). call: insurance claim status line. note: field note from a transcript file.")
    parser.add_argument("--transcript", default=None,
                        help="note mode: path to a utf-8 transcript")
    parser.add_argument("--phone", action="store_true",
                        help="band-limit mic input to 8 kHz telephone quality")
    parser.add_argument("--api-latency", type=float, default=0.4, help="call mode: mock claims API latency (s)")
    parser.add_argument("--api-failure-rate", type=float, default=0.0, help="call mode: mock API failure rate 0-1")
    parser.add_argument("--api-down", action="store_true", help="call mode: mock API never answers")
    try:
        asyncio.run(main(parser.parse_args()))
    except KeyboardInterrupt:
        pass
