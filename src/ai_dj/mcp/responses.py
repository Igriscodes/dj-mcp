import uuid
from typing import Any, Dict, List, Optional
from ai_dj.errors import DJError


def success_response(
    result: Any,
    operation_id: Optional[str] = None,
    warnings: Optional[List[str]] = None,
    next_actions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "success": True,
        "operation_id": operation_id or f"op_{uuid.uuid4().hex[:8]}",
        "result": result,
        "warnings": warnings or [],
        "next_actions": next_actions or [],
    }


def error_response(
    error: DJError,
    next_actions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    err_dict = error.to_dict()
    suggested = []
    if error.suggested_tool:
        suggested.append({
            "action": error.required_action or error.suggested_tool,
            "tool": error.suggested_tool,
            "arguments": error.suggested_arguments,
        })
    return {
        "success": False,
        "error": err_dict,
        "next_actions": next_actions or suggested,
    }


def job_response(
    job_id: str,
    status: str = "running",
    operation_id: Optional[str] = None,
    instructions: Optional[str] = None,
) -> Dict[str, Any]:
    inst = (
        instructions
        or "Job has been submitted and is actively running in the background. "
        "DO NOT busy-poll job_status in a loop. Inform the user that the job has started with this job_id, "
        "or use job_wait(job_id=..., timeout_sec=60) if you need to block and wait for completion."
    )
    return {
        "success": True,
        "status": status,
        "job_id": job_id,
        "operation_id": operation_id or f"op_{uuid.uuid4().hex[:8]}",
        "instructions": inst,
        "next_actions": [
            {
                "action": "wait_for_job",
                "tool": "job_wait",
                "arguments": {"job_id": job_id, "timeout_sec": 60.0},
            }
        ],
    }
