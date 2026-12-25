# Field test with real people and real attacks

The benchmark uses public recordings. It cannot tell you how the app behaves on *your* phone with *your* screens and
prints. This protocol does, and takes about an hour. The app counts for you.

1. Install the APK and tap **Field test**.
2. Choose what is in front of the camera, tap **Record 4 seconds**, hold still at arm's length. Repeat.
3. Tap **Share CSV** at the end.

| What | How many | Vary |
|---|---|---|
| Real person | 30 or more, from 5 or more people | skin tone, glasses, beard, indoor, sunlight, backlight, dim room |
| Photo on phone | 30 | two or more phones, brightness, with and without the edges in view |
| Video on phone | 30 | blinking, talking, turning the head |
| Laptop / TV screen | 30 | at least two screens, distance |
| Printed photo | 30 | matt and glossy, flat, bent, cut out along the face |

**How it counts.** An attack counts as accepted if REAL appears *at any time* in the 4 seconds. A real person counts as
rejected if the last verdict is not REAL.

**Reading it.** With 0 of 30 accepted, the true rate can still be up to about 11 % (95 % confidence). For under 1 % you
need roughly 300 attempts per attack type without a single miss. Only photograph or film people who agreed to it.
