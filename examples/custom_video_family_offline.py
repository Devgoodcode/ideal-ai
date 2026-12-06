"""Exercise an asynchronous REST-shaped video family without network calls.

See https://gikyapi.com/openapi.json for the referenced task contract.
Run from a checkout with the existing ideal-ai package installed:
    python examples/custom_video_family_offline.py
The request and every response are synthetic. A real Giky submit requires
Bearer authentication, an idempotency key and prepaid credits. The public
model and price catalog at https://gikyapi.com/api/catalog needs no key.
"""

from ideal_ai.connector import IdealUniversalLLMConnector

TASK_ID = "00000000-0000-4000-8000-000000000001"
SYNTHETIC_OUTPUT = "https://example.invalid/clip.mp4"


def format_video(*, model_id, prompt, size, duration_seconds, **_):
    return {
        "model": model_id,
        "operation": "text-to-video",
        "input": {
            "prompt": prompt,
            "resolution": size,
            "duration_seconds": duration_seconds,
            "aspect_ratio": "16:9",
        },
    }


def fixture(status, outputs=()):
    return {
        "id": TASK_ID,
        "status": status,
        "outputs": list(outputs),
        "error_code": None,
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "billed_usd": None,
    }


def scripted_caller(payload, **_):
    assert payload["operation"] == "text-to-video"
    assert payload["input"]["duration_seconds"] == 5
    accepted = fixture("queued")
    polls = [fixture("running"), fixture("succeeded", [SYNTHETIC_OUTPUT])]
    for task in polls:
        if task["id"] != accepted["id"]:
            raise RuntimeError("The polled task differs from the accepted task")
        if task["status"] == "succeeded":
            return task
        if task["status"] == "failed":
            raise RuntimeError(task["error_code"] or "The task failed")
    raise TimeoutError("No terminal result in the scripted poll sequence")


def parse_video(task):
    return task["outputs"] if task["status"] == "succeeded" else []


def main():
    connector = IdealUniversalLLMConnector(
        custom_families={
            "giky_video_fixture": {
                "formatter": format_video,
                "caller": scripted_caller,
                "parser": parse_video,
            }
        },
        custom_models={
            "giky:wan-3-0": {"families": {"video_gen": "giky_video_fixture"}}
        },
    )
    result = connector.invoke_video_generation(
        "giky", "wan-3-0", "A toy boat on a still pond", size="720p",
        duration_seconds=5,
    )
    assert result["videos"] == [SYNTHETIC_OUTPUT]
    assert result["raw"]["billed_usd"] is None
    assert parse_video(fixture("needs_review")) == []
    print("Passed the offline custom video family fixture.")


if __name__ == "__main__":
    main()
