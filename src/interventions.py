"""Attack choices at one shared decision frame. Shirt numbers identify attackers."""

from .defense import evaluate_event

PATHS = ("carry-pass", "carry-shot", "pass-shot", "switch-receiver", "pass-timing", "shot-timing")


def endpoints(path, meta, receiver=19, alternative=14):
    """Resolve explicit interventions in the attacking lineup, without future annotations."""
    def attack(kind, number=None, seconds=1.0, timed=False):
        target = -1
        label = kind.title()
        if kind == "pass":
            matches = [i for i, n in enumerate(meta["shirts"][:11]) if n == number]
            if len(matches) != 1 or matches[0] in (meta["actor"], meta["gka"]):
                raise ValueError(f"#{number} must be a different outfield teammate")
            target = matches[0]
            label += f" #{number}"
        if timed:
            label += f" +{seconds:.1f} s"
        return dict(kind=kind, receiver=target, seconds=0.0 if kind == "carry" else seconds,
                    label=label)

    if path not in PATHS:
        raise ValueError(f"Unknown intervention: {path}")
    if path == "switch-receiver":
        if receiver == alternative:
            raise ValueError("Choose two different receivers")
        return attack("pass", receiver), attack("pass", alternative)
    a, b = path.split("-")
    if b == "timing":
        return attack(a, receiver, 0.5, True), attack(a, receiver, 1.5, True)
    return attack(a, receiver), attack(b, receiver)


def path_gap(x, hist, profile, meta, level):
    """Evaluate the tasks on this forecast only. Never score a fictitious receiver."""
    a, b = meta["start_event"], meta["end_event"]

    def gap(event):
        return evaluate_event(x, hist, profile, meta, event)["gap"]

    if a["kind"] == b["kind"] and a["receiver"] == b["receiver"]:
        return gap(dict(a, seconds=(1 - level) * a["seconds"] + level * b["seconds"]))
    if level == 0:
        return gap(a)
    if level == 1:
        return gap(b)
    return (1 - level) * gap(a) + level * gap(b)
