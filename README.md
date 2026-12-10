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

Speaker A plays directly and can't be delayed. Speaker B gets amplify's own delay (about 80 ms)
on top of its Bluetooth delay, so this only lines up if speaker A is the slower one.

4. While it runs, line the speakers up by ear:
   - `1 120` sets speaker 1's delay to 120 ms
   - `2 +10` / `2 -10` nudges speaker 2
   - `v 1 80` sets speaker 1's volume to 80%
   - `s` shows the state of every speaker
   - `q` quits

   Start by adding delay to whichever speaker sounds earlier. Delay and volume are saved per
   speaker in `%APPDATA%\amplify\settings.txt` and reused next time.

   If a speaker drops out (switched off, out of range), amplify keeps trying to reconnect it
   every 2 seconds while the others keep playing.

5. Or let amplify line them up with a microphone. Start with `--mic`:

   ```
   amplify play --to "JBL" --to "Sony" --mic "Microphone"
   ```

   Put the microphone where you listen, keep the room quiet and type `c`. Each speaker plays a
   short chirp in turn (about 8 seconds for two speakers). amplify measures how late each one
   arrives, sets the delays and saves them. `c -20` plays the chirp 20 dB quieter.

## macOS

macOS can't record system audio directly. Install a loopback device such as BlackHole, set it as
the system output, then:

```
amplify play --source "BlackHole" --to "JBL" --to "Sony"
```

## Limits

- Some laptop Bluetooth adapters stutter when streaming to two speakers. A USB Bluetooth dongle for
  the second speaker usually fixes this.
- amplify adds about 80 ms of its own delay to every speaker, on top of the speaker's own delay.
