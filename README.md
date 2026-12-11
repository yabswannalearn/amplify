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
2. Double-click `amplify.exe`. The window lists your outputs under "Speakers". Use the stereo
   entry for each speaker, not the "Hands-Free" one.
3. Choose a setup:

**Full control (recommended):** set the Windows default output to a device you don't listen to,
for example the monitor with its own volume turned down. Tick both speakers. Do not mute that
output in Windows or set it to 0%: amplify copies what Windows sends to it, so its Windows volume
is the master volume for all speakers.

**Simple:** keep speaker A as the Windows default output and tick only speaker B. Speaker A
plays directly and can't be delayed. Speaker B gets amplify's own delay (about 80 ms) on top of
its Bluetooth delay, so this only lines up if speaker A is the slower one.

4. Press Start. Every ticked speaker has a delay slider and a volume slider. While it plays, it
   also shows its state and a level meter.
5. Line the speakers up by ear: add delay to whichever speaker sounds earlier.
6. Or let amplify line them up. Under "Sync with microphone", choose a microphone, put it where
   you listen, keep the room quiet and press "Sync with microphone". Each speaker plays a short
   chirp in turn (about 8 seconds for two speakers). amplify measures how late each one
   arrives and sets the delays. It changes nothing unless it hears at least two speakers.
   "Test sound level" makes the chirp quieter.

More about the window:

- "Source" is the output amplify copies. Leave it on "Windows default output" unless your audio
  plays on another output. The source is never in the speaker list. To use that device as a
  speaker, make another output the source.
- Changing the source or the ticked speakers while playing restarts the audio for a moment.
- New devices appear by themselves while stopped. While playing, press Refresh.
- If a speaker drops out (switched off, out of range), amplify keeps trying to reconnect it
  every 2 seconds while the others keep playing.
- The source, the ticked speakers, the microphone and each speaker's delay and volume are saved
  in `%APPDATA%\amplify\settings.txt` and reused next time.

## Command line

Everything also works without the window. `amplify list` shows the device names, and `play`
starts the two setups from above:

```
amplify play --to "JBL" --to "Sony"
amplify play --to "Sony"
```

A name can be any unique part of the device name. While it runs:

- `1 120` sets speaker 1's delay to 120 ms
- `2 +10` / `2 -10` nudges speaker 2
- `v 1 80` sets speaker 1's volume to 80%
- `s` shows the state of every speaker
- `q` quits

To line the speakers up with a microphone, start with `--mic` and type `c` (`c -20` plays the
chirp 20 dB quieter):

```
amplify play --to "JBL" --to "Sony" --mic "Microphone"
```

Delays and volumes go to the same settings file as the window's.

## macOS

Not tested on a Mac yet. macOS can't record system audio directly, and the window only offers
outputs as the source, so use the command line. Install a loopback device such as BlackHole, set
it as the system output, then:

```
amplify play --source "BlackHole" --to "JBL" --to "Sony"
```

## Limits

- Some laptop Bluetooth adapters stutter when streaming to two speakers. A USB Bluetooth dongle for
  the second speaker usually fixes this.
- amplify adds about 80 ms of its own delay to every speaker, on top of the speaker's own delay.
