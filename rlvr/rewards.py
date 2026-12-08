"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line


def _completion_contents(completions) -> list[str]:
    if not isinstance(completions, list):
        raise ValueError("completions must be a list")
    contents = []
    for completion in completions:
        if (not isinstance(completion, list) or len(completion) != 1
                or not isinstance(completion[0], dict)
                or not isinstance(completion[0].get("content"), str)):
            raise ValueError("each completion must contain one message with string content")
        contents.append(completion[0]["content"])
    return contents


def _validate_max_len(max_len) -> None:
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len must be a positive integer")


def _validate_completion_ids(completion_ids, max_len: int) -> None:
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list")
    _validate_max_len(max_len)
    for ids in completion_ids:
        if not isinstance(ids, list):
            raise ValueError("each completion token sequence must be a list")
        if any(isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0
               for token_id in ids):
            raise ValueError("token IDs must be non-negative integers")


def _eos_ids(kwargs) -> set[int]:
    eos_ids = set()
    eos_token_id = kwargs.get("eos_token_id")
    if eos_token_id is not None:
        if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int) or eos_token_id < 0:
            raise ValueError("eos_token_id must be a non-negative integer or None")
        eos_ids.add(eos_token_id)

    eos_token_ids = kwargs.get("eos_token_ids")
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, list):
            raise ValueError("eos_token_ids must be a list or None")
        for token_id in eos_token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
                raise ValueError("eos_token_ids must contain non-negative integers")
            eos_ids.add(token_id)
    return eos_ids


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    contents = _completion_contents(completions)
    if not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("answer and completion_ids must be lists")
    if len(contents) != len(answer) or len(contents) != len(completion_ids):
        raise ValueError("completions, answers, and completion_ids must have matching lengths")
    if any(not isinstance(value, str) for value in answer):
        raise ValueError("answers must be strings")

    max_len = kwargs.get("max_len", 128)
    _validate_completion_ids(completion_ids, max_len)
    eos_ids = _eos_ids(kwargs)
    scores = []
    for text, expected, ids in zip(contents, answer, completion_ids):
        truncated = len(ids) >= max_len and eos_ids.isdisjoint(ids)
        scores.append(verify_final_line(text, expected, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    contents = _completion_contents(completions)
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in contents]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    _validate_max_len(max_len)
    if isinstance(cache, bool) or not isinstance(cache, int) or not 1 <= cache <= max_len:
        raise ValueError("cache must be an integer between 1 and max_len")
    _validate_completion_ids(completion_ids, max_len)

    start = max_len - cache
    penalties = []
    for ids in completion_ids:
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append(-((length - start) / cache))
    return penalties
