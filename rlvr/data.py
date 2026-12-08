"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a string")

    tokens = []
    index = 0
    while index < len(expr):
        char = expr[index]
        if char.isspace():
            index += 1
        elif "0" <= char <= "9":
            start = index
            while index < len(expr) and "0" <= expr[index] <= "9":
                index += 1
            tokens.append(("number", expr[start:index], start, index))
        elif char in "+-*()":
            tokens.append((char, char, index, index + 1))
            index += 1
        else:
            raise ValueError("invalid character in expression")

    position = 0

    def parse_atom():
        nonlocal position
        if position >= len(tokens):
            raise ValueError("expected an integer or parenthesized expression")
        kind, value, _, end = tokens[position]
        if kind == "-":
            position += 1
            if position >= len(tokens):
                raise ValueError("unary minus must precede an integer literal")
            next_kind, digits, next_start, _ = tokens[position]
            if next_kind != "number" or next_start != end:
                raise ValueError("unary minus must immediately precede an integer literal")
            position += 1
            normalized = digits.lstrip("0") or "0"
            return "-" + normalized if normalized != "0" else "0"
        if kind == "number":
            position += 1
            return value.lstrip("0") or "0"
        if kind == "(":
            position += 1
            node = parse_sum()
            if position >= len(tokens) or tokens[position][0] != ")":
                raise ValueError("unmatched opening parenthesis")
            position += 1
            return node
        raise ValueError("expected an integer or parenthesized expression")

    def combine(left, operator, right):
        if operator in ("+", "*") and right < left:
            left, right = right, left
        return "(" + left + operator + right + ")"

    def parse_product():
        nonlocal position
        node = parse_atom()
        while position < len(tokens) and tokens[position][0] == "*":
            operator = tokens[position][0]
            position += 1
            node = combine(node, operator, parse_atom())
        return node

    def parse_sum():
        nonlocal position
        node = parse_product()
        while position < len(tokens) and tokens[position][0] in ("+", "-"):
            operator = tokens[position][0]
            position += 1
            node = combine(node, operator, parse_product())
        return node

    if not tokens:
        raise ValueError("expression must not be empty")
    result = parse_sum()
    if position != len(tokens):
        raise ValueError("unexpected token in expression")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if (not isinstance(heldout_families, tuple)
            or any(not isinstance(family, str) or not family for family in heldout_families)):
        raise ValueError("heldout_families must contain non-empty strings")

    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dictionary")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("each row must have a non-empty string id")
        if not isinstance(family, str) or not family:
            raise ValueError("each row must have a non-empty string family")
        if not isinstance(expr, str):
            raise ValueError("each row must have a string expr")
        if (not isinstance(prompt, list)
                or any(not isinstance(message, dict)
                       or not isinstance(message.get("role"), str)
                       or not isinstance(message.get("content"), str)
                       for message in prompt)):
            raise ValueError("each row must have a list of chat messages")
        if not isinstance(split, str) or split not in priority:
            raise ValueError("each row must have a valid split")
        if family not in heldout_families and split not in ("train_pool", "dev"):
            raise ValueError("non-heldout families must use train_pool or dev")

        effective_split = "heldout" if family in heldout_families else split
        try:
            row_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
            row_json.encode("utf-8")
            row_prompt_hash = prompt_hash(prompt)
        except (TypeError, ValueError, UnicodeError) as error:
            raise ValueError("row must contain JSON-serializable data") from error
        fingerprint = expr_fingerprint(expr)
        prepared.append(
            (task_id, priority[effective_split], row_json, row,
             effective_split, row_prompt_hash, fingerprint)
        )

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))
    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids = set()
    seen_prompts = set()
    seen_fingerprints = set()
    for task_id, _, _, row, split, row_prompt_hash, fingerprint in prepared:
        if (task_id in seen_ids or row_prompt_hash in seen_prompts
                or fingerprint in seen_fingerprints):
            continue
        result[split].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(row_prompt_hash)
        seen_fingerprints.add(fingerprint)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p must be a finite number in [0, 1]")
    if p < 0 or p > 1 or (isinstance(p, float) and not math.isfinite(p)):
        raise ValueError("p must be a finite number in [0, 1]")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G must be an integer of at least 1")
    return float(p ** G + (1 - p) ** G)


def _validated_passrates(passrates: list[dict]) -> dict[str, tuple[str, int]]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")

    records = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("each passrate must be a dictionary")
        task_id = row.get("id")
        family = row.get("family")
        correct = row.get("c")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("each passrate must have a non-empty string id")
        if not isinstance(family, str) or not family:
            raise ValueError("each passrate must have a non-empty string family")
        if isinstance(correct, bool) or not isinstance(correct, int) or not 0 <= correct <= 8:
            raise ValueError("c must be an integer from 0 to 8")
        if "n" in row and (isinstance(row["n"], bool) or row["n"] != 8):
            raise ValueError("n, when present, must equal 8")
        if task_id in records:
            raise ValueError("passrate IDs must be unique")
        records[task_id] = (family, correct)
    return records


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if (isinstance(lo, bool) or not isinstance(lo, int)
            or isinstance(hi, bool) or not isinstance(hi, int)
            or not 0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must satisfy 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be a boolean")

    records = _validated_passrates(passrates)
    eligible = sorted(
        [
            (task_id, family, correct)
            for task_id, (family, correct) in records.items()
            if lo <= correct <= hi
        ],
        key=lambda item: (abs(item[2] - 4), item[0]),
    )
    if len(eligible) < n:
        raise ValueError("not enough eligible IDs")
    if n == 0:
        return []
    if not per_family:
        return [task_id for task_id, _, _ in eligible[:n]]

    by_family = {}
    for task_id, family, _ in eligible:
        by_family.setdefault(family, []).append(task_id)
    selected = []
    positions = {family: 0 for family in by_family}
    while len(selected) < n:
        for family in sorted(by_family):
            position = positions[family]
            if position < len(by_family[family]):
                selected.append(by_family[family][position])
                positions[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not isinstance(ids, list):
        raise ValueError("ids must be a list")
    records = _validated_passrates(passrates)
    zero_std_prob(0, G)
    if any(not isinstance(task_id, str) or not task_id for task_id in ids):
        raise ValueError("ids must contain non-empty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("requested IDs must be unique")
    if any(task_id not in records for task_id in ids):
        raise ValueError("requested ID is missing from passrates")
    if not ids:
        return 0.0
    return sum(zero_std_prob(records[task_id][1] / 8, G) for task_id in ids) / len(ids)
