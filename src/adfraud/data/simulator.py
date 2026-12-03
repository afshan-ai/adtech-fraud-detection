"""Synthetic click stream with KNOWN bot labels, same schema as TalkingData.

Why: the real dataset only has a proxy label (download / no download). With a
simulator you know exactly which clicks are bots, so you can measure precision,
recall, drift and money saved honestly.

Bot types (column `bot_type`):
  burst : one IP fires hundreds of clicks within minutes
  farm  : many IPs share a device/os profile and click at a regular rhythm
  spam  : steady flood of clicks on a few channels from random IPs
  slow  : NEW pattern that only appears near the end (tests drift): each IP
          clicks at a very regular, slow rhythm that looks human by volume
"""
import argparse

import numpy as np
import pandas as pd

T0 = pd.Timestamp("2017-11-06 00:00:00")


def _zipf(k):
    p = 1.0 / np.arange(1, k + 1)
    return p / p.sum()


def _frame(ip, t, app, device, os_, channel, bot_type, conv):
    n = len(ip)
    return pd.DataFrame({
        "ip": np.asarray(ip),
        "app": np.asarray(app),
        "device": np.asarray(device),
        "os": np.asarray(os_),
        "channel": np.asarray(channel),
        "click_time": T0 + pd.to_timedelta(np.clip(np.asarray(t), 0, None).astype("int64"), unit="s"),
        "is_attributed": np.asarray(conv).astype(int),
        "is_bot": np.full(n, 0 if bot_type == "human" else 1),
        "bot_type": np.full(n, bot_type),
    })


def simulate(n_human_clicks=300_000, days=4, seed=42, human_conv=0.02, novel_from=0.8):
    """Return a time-sorted DataFrame of clicks. `novel_from` is the fraction of
    the time span after which the unseen 'slow' bot pattern starts to appear."""
    rng = np.random.default_rng(seed)
    span = days * 86_400
    frames = []

    # humans: many IPs, few clicks each, random times, ~2% download
    n = n_human_clicks
    frames.append(_frame(
        ip=rng.integers(1_000, 300_000, n),
        t=rng.integers(0, span, n),
        app=rng.choice(60, n, p=_zipf(60)) + 1,
        device=np.where(rng.random(n) < 0.9, 1, rng.integers(2, 300, n)),
        os_=rng.integers(1, 60, n),
        channel=rng.integers(1, 250, n),
        bot_type="human",
        conv=rng.random(n) < human_conv,
    ))

    def _start(i, n_events, longest):
        """Evenly spaced start times with jitter, so each period sees each bot type."""
        return int((i + rng.random()) / n_events * (span - longest))

    # burst bots: a single IP, hundreds of clicks in a few minutes
    for i in range(40):
        k = int(rng.integers(150, 500))
        start = _start(i, 40, 3600)
        width = int(rng.integers(300, 1800))
        frames.append(_frame(
            ip=np.full(k, rng.integers(400_000, 420_000)),
            t=start + np.sort(rng.integers(0, width, k)),
            app=np.full(k, rng.integers(1, 60)),
            device=np.ones(k, dtype=int),
            os_=np.full(k, rng.integers(1, 60)),
            channel=np.full(k, rng.integers(1, 250)),
            bot_type="burst",
            conv=rng.random(k) < 0.001,
        ))

    # device farms: 100 IPs, shared device/os, clicks on a regular rhythm
    for f in range(12):
        n_ips = 100
        per_ip = int(rng.integers(15, 30))
        base = _start(f, 12, 7200)
        ips = rng.integers(430_000, 460_000, n_ips)
        period = rng.uniform(45, 75)
        t = (base + rng.uniform(0, 600, (n_ips, 1))
             + period * np.arange(per_ip)[None, :]
             + rng.normal(0, 2, (n_ips, per_ip))).astype(int).ravel()
        k = n_ips * per_ip
        frames.append(_frame(
            ip=np.repeat(ips, per_ip),
            t=t,
            app=np.full(k, rng.integers(1, 60)),
            device=np.full(k, 2 + f),
            os_=np.full(k, rng.integers(1, 60)),
            channel=np.full(k, rng.integers(1, 250)),
            bot_type="farm",
            conv=rng.random(k) < 0.002,
        ))

    # click spam: steady flood on a few channels from random IPs
    for i in range(10):
        k = 1_500
        start = _start(i, 10, 3 * 3600)
        frames.append(_frame(
            ip=rng.integers(460_000, 600_000, k),
            t=start + rng.integers(0, 3 * 3600, k),
            app=np.full(k, rng.integers(1, 60)),
            device=np.ones(k, dtype=int),
            os_=rng.integers(1, 60, k),
            channel=np.full(k, rng.integers(1, 250)),
            bot_type="spam",
            conv=rng.random(k) < 0.001,
        ))

    # slow bots: unseen pattern, only in the final part of the time span
    for _ in range(150):
        per_ip = 40
        lo = int(novel_from * span)
        hi = span - per_ip * 450
        start = int(rng.integers(lo, hi))
        period = rng.uniform(400, 440)
        frames.append(_frame(
            ip=np.full(per_ip, rng.integers(600_000, 650_000)),
            t=start + period * np.arange(per_ip) + rng.normal(0, 5, per_ip),
            app=np.full(per_ip, rng.integers(1, 60)),
            device=np.ones(per_ip, dtype=int),
            os_=np.full(per_ip, rng.integers(1, 60)),
            channel=np.full(per_ip, rng.integers(1, 250)),
            bot_type="slow",
            conv=rng.random(per_ip) < 0.001,
        ))

    df = pd.concat(frames, ignore_index=True)
    for c, dt in [("ip", "uint32"), ("app", "uint16"), ("device", "uint16"),
                  ("os", "uint16"), ("channel", "uint16"), ("is_attributed", "uint8")]:
        df[c] = df[c].astype(dt)
    return df.sort_values("click_time", kind="stable").reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/interim/sim_clicks.csv")
    ap.add_argument("--n-human-clicks", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    sim = simulate(n_human_clicks=args.n_human_clicks, seed=args.seed)
    sim.to_csv(args.out, index=False)
    print(f"wrote {len(sim):,} clicks to {args.out} ({sim['is_bot'].mean():.1%} bots)")
