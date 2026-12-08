"""Scalar exercises for grouped policy objectives."""

import math


def _is_finite_number(value) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value))


def _sample_std(values: list[float], mean: float) -> float:
    if len(values) < 2:
        return 0.0
    return math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or any(not _is_finite_number(value) for value in rewards):
        raise ValueError("rewards must be a list of finite numbers")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G must be a positive integer")
    if not _is_finite_number(eps) or eps < 0:
        raise ValueError("eps must be finite and non-negative")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale must be 'group', 'batch', or 'none'")
    if len(rewards) % G:
        raise ValueError("rewards length must be a multiple of G")
    if not rewards:
        return [], 0.0

    batch_mean = math.fsum(rewards) / len(rewards)
    batch_std = _sample_std(rewards, batch_mean)
    advantages = []
    zero_std_groups = 0
    for start in range(0, len(rewards), G):
        group = rewards[start:start + G]
        group_mean = math.fsum(group) / G
        group_std = _sample_std(group, group_mean)
        used_std = batch_std if scale == "batch" else group_std
        if used_std <= 1e-8:
            zero_std_groups += 1

        if scale == "none":
            denominator = 1.0
        else:
            denominator = used_std + eps
        if denominator == 0:
            advantages.extend(0.0 for _ in group)
        else:
            advantages.extend((value - group_mean) / denominator for value in group)

    return advantages, zero_std_groups / (len(rewards) // G)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_finite_number(ratio) or ratio < 0:
        raise ValueError("ratio must be finite and non-negative")
    if not _is_finite_number(adv):
        raise ValueError("adv must be finite")
    if not _is_finite_number(eps_low) or eps_low < 0:
        raise ValueError("eps_low must be finite and non-negative")
    if eps_high is None:
        eps_high = eps_low
    elif not _is_finite_number(eps_high) or eps_high < 0:
        raise ValueError("eps_high must be finite and non-negative")

    clipped_ratio = min(max(ratio, 1 - eps_low), 1 + eps_high)
    return -min(ratio * adv, clipped_ratio * adv)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if (not isinstance(per_token, list) or not isinstance(mask, list)
            or len(per_token) != len(mask)):
        raise ValueError("per_token and mask must be lists with matching rows")
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type must be 'grpo' or 'dapo'")

    completion_means = []
    kept_losses = []
    for losses, row_mask in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(row_mask, list) or len(losses) != len(row_mask):
            raise ValueError("each loss row and mask row must be matching lists")
        if any(not _is_finite_number(value) for value in losses):
            raise ValueError("token losses must be finite numbers")
        if any(isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1)
               for value in row_mask):
            raise ValueError("mask values must be integers 0 or 1")
        kept = [value for value, keep in zip(losses, row_mask) if keep == 1]
        kept_losses.extend(kept)
        completion_means.append(math.fsum(kept) / len(kept) if kept else 0.0)

    if loss_type == "grpo":
        return math.fsum(completion_means) / len(completion_means) if completion_means else 0.0
    return math.fsum(kept_losses) / len(kept_losses) if kept_losses else 0.0
