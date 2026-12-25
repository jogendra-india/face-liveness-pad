"""Build the store graphics from emulator screenshots (ScreensTest) with headless Chrome or Edge.

usage: python tools/make_store_graphics.py <folder with en/ and hi/ screenshots> <browser executable>
"""
import base64, re, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
CARDS = [  # screenshot, background, headline and line under it in both languages
    ("01_real", "#0f766e", ("Real person?<br>Know in a moment", "Just look at the camera. No blinking, no head turns."), ("असली इंसान?<br>तुरंत पता चलेगा", "बस कैमरे की ओर देखें। पलक झपकाना या सिर घुमाना नहीं।")),
    ("02_phone", "#991b1b", ("A photo or video<br>on a phone? Flagged", "Looks for the traces that screens leave in a picture."), ("फ़ोन पर फ़ोटो या<br>वीडियो? पकड़ में", "स्क्रीन से तस्वीर में आने वाले निशान पहचानता है।")),
    ("03_print", "#9a3412", ("Printed photo?<br>Flagged too", "Checks the face and what is around it."), ("छपी हुई फ़ोटो?<br>वह भी पकड़ में", "चेहरा और उसके आसपास, दोनों देखता है।")),
    ("04_low_light", "#1e3a8a", ("Tells you when<br>it needs more light", "The screen brightens to help in a dark room."), ("रोशनी कम हो<br>तो खुद बताता है", "अँधेरे कमरे में स्क्रीन की चमक बढ़ जाती है।")),
    ("05_field_test", "#334155", ("Measure it on<br>your own phone", "Built-in field test with a CSV report. Sample data shown."), ("अपने फ़ोन पर<br>खुद जाँचें", "फ़ील्ड टेस्ट और CSV रिपोर्ट। दिखाया गया डेटा नमूना है।")),
]
CSS = """*{margin:0;box-sizing:border-box}body{width:1080px;height:1920px;overflow:hidden;color:#fff;font-family:'Segoe UI','Nirmala UI',sans-serif;text-align:center}
h1{font-size:88px;line-height:1.18;font-weight:700;padding-top:90px;letter-spacing:-1px}p{font-size:38px;line-height:1.35;margin:26px 90px 0;opacity:.92}
.ph{width:760px;margin:56px auto 0;padding:20px;background:#0b0f13;border-radius:64px;box-shadow:0 30px 80px #0008}.ph img{display:block;width:720px;border-radius:46px}"""


def icon(size):
    vec = (ROOT / "android/app/src/main/res/drawable/ic_fg.xml").read_text(encoding="utf8")
    a = lambda tag, k: (re.search(rf'android:{k}="([^"]*)"', tag) or [None, None])[1]
    w, h = re.search(r'viewportWidth="([\d.]+)"', vec)[1], re.search(r'viewportHeight="([\d.]+)"', vec)[1]
    paths = "".join(f'<path d="{a(t, "pathData")}" fill="{a(t, "fillColor") or "none"}" stroke="{a(t, "strokeColor") or "none"}" stroke-width="{a(t, "strokeWidth") or 0}" stroke-linecap="{a(t, "strokeLineCap") or "butt"}"/>' for t in re.findall(r"<path[^>]*>", vec, re.S))
    # Launchers show the inner 72 of 108 units of an adaptive icon.
    m = float(w) / 6; return f'<svg width="{size}" height="{size}" viewBox="{m} {m} {float(w) - 2 * m} {float(h) - 2 * m}">{paths}</svg>'


def shoot(browser, html, out, w, h):
    from PIL import Image
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        f = Path(t) / "p.html"; f.write_text(f"<meta charset=utf8>{html}", encoding="utf8"); png = Path(t) / "o.png"
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1", f"--user-data-dir={t}/u", f"--window-size={w},{h + 200}", f"--screenshot={png}", f.as_uri()], check=True, capture_output=True, timeout=90)
        Image.open(png).convert("RGB").crop((0, 0, w, h)).save(out, optimize=True)
    print(out.relative_to(ROOT))


def main():
    shots, browser = Path(sys.argv[1]), sys.argv[2]
    bg = re.search(r'name="icon_bg">(#[0-9A-Fa-f]{6})<', "".join(f.read_text(encoding="utf8") for f in (ROOT / "android/app/src/main/res/values").glob("*.xml")))[1]
    for lang, i in (("en", 2), ("hi", 3)):
        for card in CARDS:
            img = base64.b64encode((shots / lang / f"{card[0]}.png").read_bytes()).decode(); head, sub = card[i]
            shoot(browser, f'<style>{CSS}body{{background:linear-gradient(170deg,{card[1]},#0b1014 130%)}}</style><h1>{head}</h1><p>{sub}</p><div class=ph><img src="data:image/png;base64,{img}"></div>', ROOT / f"playstore/screenshots/{lang}_{card[0]}.png", 1080, 1920)
    shoot(browser, f"<style>*{{margin:0}}body{{background:{bg}}}</style>{icon(512)}", ROOT / "playstore/icon-512.png", 512, 512)
    shoot(browser, f"""<style>*{{margin:0;box-sizing:border-box}}body{{width:1024px;height:500px;background:linear-gradient(120deg,#0f766e,#0b1014);color:#fff;font-family:'Segoe UI','Nirmala UI';display:flex;align-items:center;padding:0 64px;gap:56px}}
      .i{{background:{bg};border-radius:52px;width:240px;height:240px;overflow:hidden;box-shadow:0 20px 60px #0008;flex:none}}h1{{font-size:68px;line-height:1.1}}p{{font-size:31px;margin-top:20px;line-height:1.35}}</style>
      <div class=i>{icon(240)}</div><div><h1>Real face or a photo?</h1><p>Checks on your phone, without internet.<br>असली चेहरा या फ़ोटो? फ़ोन पर ही जाँच।</p></div>""", ROOT / "playstore/feature-graphic.png", 1024, 500)


if __name__ == "__main__":
    main()
