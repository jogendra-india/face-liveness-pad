"""Registry of evaluation data. Nothing here is redistributed: CI downloads it, scores it and deletes it.

third field: group used for the cross-vendor protocol. "axon" = training, "unidata" = design half + held-out half,
"fresh" = sets added on 2026-12-25 for the second model, looked at only once it is final. label(path) -> (is_attack, species) or None to skip.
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


def ibeta1(p):
    k = p.split("/")[0][:2]
    return {"1.": (0, "live"), "2.": (1, "print_cut"), "3.": (1, "print_cut"), "4.": (1, "paper_mask"), "5.": (1, "paper_mask"),
            "6.": (1, "replay_monitor"), "7.": (1, "replay_phone")}.get(k)


def pcweb(p):
    """RGB half of a PC webcam set; the infrared half is of no use to an RGB model."""
    k = p.split("/")[2] if "/RGB/" in p else ""
    return {"01": (1, "print_cut"), "02": (1, "print_cut"), "03": (1, "paper_mask"), "04": (1, "paper_mask")}.get(k[:2])


def id_selfies(p):
    """Current selfies. Documents are left out, and so are old pictures, which may be photos of photos."""
    return (0, "live") if re.search(r"/Phone_[^/]*$|/selfies/[^/]*$", p) else None


def webcam(p):
    return (0, "live") if re.search(r"/Webcam_[^/]*$", p) else None


def only_selfies(p):
    return (0, "live") if p.split("/")[-1].lower().startswith("selfie") else None


PAD = {"1": (0, "live"), "2.2": (1, "print_cut"), "3.1": (1, "print_cut"), "5.2": (1, "print_cut"), "6.2": (1, "print"), "7.2": (1, "print"),
       "8.1": (1, "print"), "3.2": (1, "paper_mask"), "4.1": (1, "paper_mask"), "6.1": (1, "paper_mask"), "7.1": (1, "paper_mask"),
       "8.2": (1, "silicone_mask"), "9.2": (1, "silicone_mask"), "9.1": (1, "replay_monitor"), "12.1": (1, "replay_monitor"),
       "10.1": (1, "replay_phone"), "11.1": (1, "replay_tablet")}


def pad_code(p):
    """Files are called <attack code with _ for .>__<person>_<video>."""
    return PAD.get(p.split("/")[-1].split("__")[0].replace("_", "."))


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
    "axon_ibeta1": ("AxonData/ibeta-level-1-certification", "cc-by-4.0", "axon", ibeta1),
    "axon_idselfie": ("AxonData/Selfie_and_Official_ID_Photo_Dataset", "cc-by-4.0", "axon", id_selfies),
    "axon_webcam": ("AxonData/Selfie_and_Official_ID_Photo_Dataset", "cc-by-4.0", "axon", webcam),
    "axon_portraits": ("AxonData/Black_People_Face_Recognition", "cc-by-4.0", "axon", const(0, "live")),
    "axon_pcweb": ("AxonData/pc-web-ir-rgb-webcam-dataset-ibeta-level-1", "cc-by-nc-4.0", "axon", pcweb),
    "axon_replay2": ("AxonData/replay-attack-dataset", "cc-by-nc-4.0", "axon", lambda p: (1, "replay_monitor" if "Replay_PC" in p else "replay_phone")),
    "fresh_asian": ("UniDataPro/asian-face-presentation-attack-detection", "cc-by-nc-nd-4.0", "fresh", pad_code),
    "fresh_african": ("UniDataPro/african-face-presentation-attack-detection", "cc-by-nc-nd-4.0", "fresh", pad_code),
    "fresh_latino": ("UniDataPro/latino-face-presentation-attack-detection", "cc-by-nc-nd-4.0", "fresh", pad_code),
    "fresh_replay": ("UniqueData/display-spoof-attack", "cc-by-nc-nd-4.0", "fresh", const(1, "replay_mixed")),
    "fresh_real": ("UniDataPro/face-anti-spoofing", "cc-by-nc-nd-4.0", "fresh", const(0, "live")),
    "fresh_real2": ("UniqueData/celeba-spoof-dataset", "cc-by-nc-nd-4.0", "fresh", const(0, "live")),
    "fresh_selfie_id": ("UniDataPro/Selfie-with-ID", "cc-by-nc-nd-4.0", "fresh", only_selfies),
    "fresh_women": ("UniqueData/female-selfie-image-dataset", "cc-by-nc-nd-4.0", "fresh", const(0, "live")),
    "fresh_men": ("UniqueData/male-selfie-image-dataset", "cc-by-nc-nd-4.0", "fresh", const(0, "live")),
}
# May be used in a product: the head can be trained on these alone.
COMMERCIAL = {k for k, v in DATASETS.items() if v[1] in ("cc-by-4.0", "apache-2.0")}
MEDIA = re.compile(r"\.(mp4|mov|3gp|avi|mkv|webm|jpe?g|png)$", re.I)
VIDEO = re.compile(r"\.(mp4|mov|3gp|avi|mkv|webm)$", re.I)
