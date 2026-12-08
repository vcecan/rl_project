from twc_rl.env import Obs

SYSTEM = "You are tidying a house. Choose the next action."


def build_prompt(tokenizer, obs: Obs, history: list[tuple[str, str]], max_tokens: int = 400) -> str:
    def render(text: str, hist: list[tuple[str, str]]) -> str:
        recent = "\n".join(f"> {a}\n{r.strip()}" for a, r in hist)
        user = (f"Goal: {obs.goal.strip()}\nObservation: {text.strip()}\n"
                f"Inventory: {obs.inventory.strip()}\nRecent:\n{recent}")
        if tokenizer is None:
            return user
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)

    hist = history[-3:]
    if tokenizer is None:
        return render(obs.text, hist)

    def n(s: str) -> int:
        return len(tokenizer(s).input_ids)

    while hist and n(render(obs.text, hist)) > max_tokens:
        hist = hist[1:]  # drop oldest first
    if n(render(obs.text, hist)) <= max_tokens:
        return render(obs.text, hist)
    # still too long: keep the largest tail of the observation that fits
    ids = tokenizer(obs.text).input_ids
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if n(render(tokenizer.decode(ids[-mid:]), hist)) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return render(tokenizer.decode(ids[-lo:]) if lo else "", hist)
