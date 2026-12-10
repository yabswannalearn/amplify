# amplify

Plays your computer's audio on several speakers at once, including different Bluetooth models.
Each speaker gets its own delay so you can line them up, and small automatic speed corrections
keep them in sync over time.

## Build

```
cargo build --release
```

The program is `target\release\amplify.exe`.

## Use (Windows)

1. Pair and connect the speakers in Windows Bluetooth settings.
2. Run `amplify list` to see device names. Use the stereo entry for each speaker,
   not the "Hands-Free" one.
3. Choose a setup:

**Full control (recommended):** set the Windows default output to a device you don't listen to,
for example the monitor with its own volume turned down. Then send to both speakers:

```
amplify play --to "JBL" --to "Sony"
```

**Simple:** keep speaker A as the Windows default output and only add speaker B:

```
amplify play --to "Sony"
```

Speaker A plays directly and can't be delayed, so this only works if B can be delayed to match A.

4. While it runs, line the speakers up by ear:
   - `1 120` sets speaker 1's delay to 120 ms
   - `2 +10` / `2 -10` nudges speaker 2
   - `q` quits

   Start by adding delay to whichever speaker sounds earlier. Delays are saved per speaker in
   `%APPDATA%\amplify\delays.txt` and reused next time.

## macOS

macOS can't record system audio directly. Install a loopback device such as BlackHole, set it as
the system output, then:

```
amplify play --source "BlackHole" --to "JBL" --to "Sony"
```

## Limits

- Some laptop Bluetooth adapters stutter when streaming to two speakers. A USB Bluetooth dongle for
  the second speaker usually fixes this.
- Resampling is linear interpolation: fine for listening, not studio quality.
