"""Registry of evaluation data. Nothing here is redistributed: CI downloads it, scores it and deletes it.

role: vendor group used for the cross-vendor protocol. label(path) -> (is_attack, species) or None to skip.
"""
import re

L1 = {"print": "print", "print_cut": "print_cut", "outline": "print_cut", "mask": "paper_mask", "mask_cut": "paper_mask",
      "monitor": "replay_monitor", "silicone": "silicone_mask"}


def const(attack, species):
    return lambda p: (attack, species)


def by_folder(p):
    k = p.split("/")[-2]
    return (0, "live") if k == "real" else ((1, L1[k]) if k in L1 else None)


def second(p):
    k = p.split("/")[0]
    return (1, {"fake_screen": "replay_mixed", "fake_printed": "print", "fake_mask": "paper_mask", "fake_mannequin": "mannequin"}[k]) if k in (
        "fake_screen", "fake_printed", "fake_mask", "fake_mannequin") else None


def multi(p):
    return (0, "live") if p.startswith("Selfies") else None


def display(p):
    return (0, "live") if "/Real/" in p else (1, "replay_monitor")


DATASETS = {
    "axon_replay_mobile": ("AxonData/Replay_attack_mobile", "cc-by-4.0", "axon", const(1, "replay_phone")),
    "axon_display": ("AxonData/Display_replay_attacks", "cc-by-4.0", "axon", display),
    "axon_print": ("AxonData/print-attack-dataset", "cc-by-4.0", "axon", const(1, "print")),
    "axon_cut": ("AxonData/Anti_Spoofing_Cut_print_attack", "cc-by-4.0", "axon", const(1, "print_cut")),
    "axon_live": ("AxonData/selfie-and-video-dataset", "cc-by-nc-4.0", "axon", const(0, "live")),
    "axon_selfies": ("AxonData/face-anti-spoofing-dataset", "cc-by-nc-4.0", "axon", multi),
    "secondlife": ("secondlife-ai/anti-spoofing", "apache-2.0", "axon", second),
    "uni_replay_pc": ("UniDataPro/anti-spoofing-replay-pc-videos", "cc-by-nc-nd-4.0", "unidata", const(1, "replay_monitor")),
    "uni_replay_phone": ("UniDataPro/anti-spoofing-replay-phone-videos", "cc-by-nc-nd-4.0", "unidata", const(1, "replay_phone")),
    "uq_webcam": ("UniqueData/web-camera-face-liveness-detection", "cc-by-nc-nd-4.0", "unidata", by_folder),
    "uq_ondevice": ("UniqueData/on-device-face-liveness-detection", "cc-by-nc-nd-4.0", "unidata", by_folder),
    "uq_replay": ("UniqueData/anti-spoofing_replay", "cc-by-nc-nd-4.0", "unidata", const(1, "replay_mixed")),
    "uq_monitors": ("UniqueData/monitors-replay-attacks-dataset", "cc-by-nc-nd-4.0", "unidata", const(1, "replay_monitor")),
    "uq_real": ("UniqueData/anti-spoofing_Real", "cc-by-nc-nd-4.0", "unidata", const(0, "live")),
    "uq_waist": ("UniqueData/anti-spoofing-real-waist-high-dataset", "cc-by-nc-nd-4.0", "unidata", const(0, "live")),
    "uq_backcam": ("UniqueData/selfie-and-video-on-back-camera", "cc-by-nc-nd-4.0", "unidata", const(0, "live")),
    "uq_selfie": ("UniqueData/selfie_and_video", "cc-by-nc-nd-4.0", "unidata", const(0, "live")),
    "ud_real": ("ud-biometrics/Anti-Spoofing-Real-Videos", "cc-by-nd-4.0", "unidata", const(0, "live")),
    "uq_asian": ("UniqueData/asian-people-liveness-detection-video-dataset", "cc-by-nc-nd-4.0", "unidata", const(0, "live")),
    "uq_black": ("UniqueData/black-people-liveness-detection-video-dataset", "cc-by-nc-nd-4.0", "unidata", const(0, "live")),
    "uq_hispanic": ("UniqueData/hispanic-people-liveness-detection-video-dataset", "cc-by-nc-nd-4.0", "unidata", const(0, "live")),
    "uq_caucasian": ("UniqueData/caucasian-people-liveness-detection-dataset", "cc-by-nc-nd-4.0", "unidata", const(0, "live")),
}
MEDIA = re.compile(r"\.(mp4|mov|3gp|avi|mkv|webm|jpe?g|png)$", re.I)
VIDEO = re.compile(r"\.(mp4|mov|3gp|avi|mkv|webm)$", re.I)
