[How it works](index.md) › A mix of a song's parts

# A mix of a song's parts

Once a song is [separated](parts.md), any of its parts can be heard alone. But one often wants something in between: the voice down, to sing over the band; the piano forward, to hear what it does behind the singer; everything but the drums. This page describes how the [Mixer](../user-guide/mixer.md) makes such
a mix while it plays, why it does not simply add up the parts, how one slider follows [whoever leads](instruments.md#who-leads), and what happens when a mix gets too loud.

The sound is made in `mix.py`, which knows nothing of the window. The trials behind it are in New ideas [§13.20](../new-ideas/instruments.md#1320-spike-a-mixer-in-the-player), and the plan is [M53](../gui-plan/m53.md). Measurements are on the 680 songs (52 hours) of the development library, all separated with their
instruments, and times are those of the development PC (an i5-14600K).

## Start from the song

`mix.of_the_song`, `mix.MixSource`.

When a song is separated, its parts add up to it exactly. But they are [stored](storage-and-cost.md#separated-parts) in Ogg Vorbis, which leaves out what the ear should not miss, each part with its own small errors. These add up too. In 20 s of 120 songs, the sum of the four stored parts is 19 dB above its error on the whole, and only
6 dB above it between 8 and 16 kHz. A mixer that added up the parts, with every slider at full, would play a slightly rough copy of a song whose file is at hand.

So the mix starts from the song's own file, and adds or takes away only what the sliders change. Let $`x`$ be the song, $`\hat{s}_p`$ the stored sound of its player $`p`$ (the drums, the bass, the voice, and each instrument of the rest, or the rest itself where none were separated), and $`g_p`$ how much of that player is wanted: 1 as recorded, 0 off. For any
number $`g_0`$, the mix can be written as

```math
y = g_0\, x + \sum_p (g_p - g_0)\, \hat{s}_p .
```

If the stored parts were perfect, $`x = \sum_p \hat{s}_p`$, and $`g_0`$ would not matter. As each has an error $`e_p`$, that of the mix is

```math
\sum_p (g_p - g_0)\, e_p ,
```

and $`g_0`$ is chosen to keep it small. The best place to start is the mean of the gains, each counting by the power $`P_p`$ of its player:

```math
\bar g = \frac{\sum_p g_p P_p}{\sum_p P_p} .
```

With all sliders at full, $`g_0 = 1`$, nothing is added, and the mix **is** the song: sample by sample, in all of 64 songs tried (MP3, FLAC and WAV), from one stretch that is read to the next and to the end. If all of them are at half, it is the song at half.

**When little is left, the parts are the better start.** To hear the voice alone, nearly all of the song would have to be taken away again, and every error would stay behind. So $`g_0`$ goes to 0 as the players that are off come to hold most of the power. With $`q`$ their share of it,

```math
g_0 = \bar g \cdot \min\Bigl(1, \max\Bigl(0, \frac{0.7 - q}{0.7 - 0.5}\Bigr)\Bigr), \qquad q = \frac{\sum_{p\,:\,g_p = 0} P_p}{\sum_p P_p} :
```

the mean while less than **50 %** is off, the parts alone from **70 %** on, and between them a gradual change, so that no slider makes a sudden step. The powers $`P_p`$ are means over the **8 s** around the moment, so a player who rests for a bar does not move $`g_0`$ either.

**How it was chosen.** The stored parts stood for the true ones and were coded once more, so that the error of any mix was known. The table says in how many small pieces of the sound (46 ms by a third of an octave) that error is less than 13 dB below the music, where it has a chance of being heard. Medians over 12 s of 70 songs with a singer:

| Mix | Parts added up | From the song, $`g_0 = 1`$ | $`g_0 = \bar g`$ |
|---|---|---|---|
| All at full | 37 % | **0** | **0** |
| Voice 6 dB down | 38 % | 4 % | **2 %** |
| Voice off | 41 % | 19 % | **17 %** |
| Drums off | 40 % | 19 % | **18 %** |
| Bass off | 40 % | 4 % | **3 %** |
| The rest off | 41 % | 38 % | **32 %** |
| Bass and drums only | **46 %** | 66 % | 58 % |
| Voice alone | **54 %** | 78 % | 71 % |

Nine rules for changing over were compared on 893 mixes of 56 songs. The best one that changes at once, at half of the power, comes within 0.7 points of the best choice for each mix. The gradual one is as good, within 0.2 points, with the instruments too, for which the best place lies a little later. Always taking the mean costs 2.4 points, and always adding up the parts 23.

**The lead has no file.** In a song with [backing voices](instruments.md#lead-and-backing-voices) the lead and they are two players in the place of the voice. Stored are the whole voice, $`\hat v`$, and the backing voices, $`\hat b`$, and the lead is their difference. With $`g_l`$ and $`g_b`$ the gains of the two, what they add to the mix is

```math
(g_l - g_0)\,(\hat v - \hat b) + (g_b - g_0)\,\hat b = (g_l - g_0)\,\hat v + (g_b - g_l)\,\hat b .
```

So the difference need not be made first, and while both sliders stand alike the backing voices are not used at all: the mix is the same as with one voice. The lead alone, as the player's list offers it, is such a mix too.

The instruments are used in place of the rest, and not beside it. To turn the piano down, the song is corrected with the piano's file alone, which brings in fewer errors than going from the song to the rest and from there to its instruments (21.9 % of the pieces against 24.1 % in 768 mixes).

## The sliders

`mix.Sliders`, `mix.rows`; the slider itself is in `gui/fader.py`.

**Which parts have one.** Whatever [plays](parts.md#how-loud-each-part-plays) in at least **1 %** of the song. The limit separates clearly: in 29 % of the songs the voice never plays, and in only 5 % is it heard now and then, in less than a twentieth of the song. The rest has a slider for all its instruments together, and each of them its own. So has the voice, where there are backing voices: one for everybody who sings, one for the lead and one for the others. The
median song has seven sliders, that of whoever leads among them, and one song in thirteen has ten or more.

**The gain.** The slider at $`v`$, from 0 to 1 at the mark of full, gives

```math
g = v^3, \qquad 0 \le g \le 2 ,
```

so it can raise a part by 6 dB, and the mark stands at four fifths of the way. As on a mixing desk, most of the way is for the loud end, where the ear tells small steps apart: halfway to the mark is −18 dB.

**What is heard of a player.** An instrument $`p`$ of the rest stands under two sliders, its own and that of the rest, and their gains multiply. *Off* on either of them silences it. The lead and the backing voices stand under the slider of the voice in the same way. If anything is *Alone*, only what is alone is heard, with two finer points: an instrument that is *Alone* itself is heard though the rest is off, and the rest *Alone* brings all its instruments but those that are off.

Everything is kept by the names of the parts and not by the song, so a mix goes on from one song to the next. What is set for a part that has no slider in a song does nothing there. Otherwise a trumpet left *Alone* would silence every song without one.

## Whoever leads

`mix.Leading`.

In a jazz record, what one wants to turn down is not always the same instrument: it is the trumpet, and then the piano. The program knows [who leads](instruments.md#who-leads) at every beat, so one slider can go with the lead. It can do so because the lead does not flicker: it changes 0.8 times a minute, and a turn lasts 43 s in the median song. Whoever leads holds 42 % of the power meanwhile (median).

This slider works on top of the leader's own. With $`g_p`$ the gain of a player as above, $`g_p^{\ell}`$ its gain with the slider of the lead counted in, and $`\lambda_p(t)`$ how far the player counts as the leader at the moment $`t`$, from 0 to 1,

```math
g_p(t) = g_p + \lambda_p(t)\, (g_p^{\ell} - g_p) .
```

**Where the change should lie** was measured on 2 387 changes of the lead in 664 songs. A player counts as playing in a beat if they are within 12 dB of their usual level while they lead:

| | two beats before | one beat before | at the change | one beat after |
|---|---|---|---|---|
| Whoever comes plays in | 46 % | 63 % | 95 % | 94 % |
| Whoever goes plays in | 52 % | 48 % | 44 % | 41 % |

A new leader often begins with a pick-up, a few notes before the turn. If the slider changed on the first beat of the turn, those notes of every solo would slip through a mix that takes the solos away. So $`\lambda_p`$ rises over the beat **before last**, is 1 from **one beat before** the turn to its end, and falls over the beat **after** it. For a moment both players may count.

It is known who leads in 663 of the 680 songs. In a solo of theirs that is the [bass or the drums](instruments.md#solos-of-the-bass-and-the-drums), and *Off* silences these too.

## The ready-made mixes

`mix.MIXES`.

Each is a setting of the same sliders: *Sing along* has the voice off, *Sing the lead* only the lead voice, *Bass and drums* these two alone, *Take the solos* whoever leads off. In a song without backing voices *Sing the lead* does the same as *Sing along*, so that it can stay on from song to song. One needed more thought. Raising the leader by 6 dB makes a song 3 dB louder, and louder nearly always sounds better, whatever was done. So ***Soloist forward*** raises whoever leads by **6 dB** and lowers everybody by **3 dB**, which keeps the song about as loud as it was. Where it is not known who leads, it does nothing, as
it would only be softer.

*Take the solos* silences the singer too while they lead (but not the backing voices), which is for 72 % of the time that anybody leads in a song with a voice (median of 450 songs).

## Over full scale

`mix.Limiter`.

A record is mastered up to full scale, so a part that is raised can take the sum above it. The [soft limiter](shadow-voice.md#the-live-voice) of the shadow and the walks bends whatever is above 0.8, which would change every loud song with its sliders at full. Here the level is lowered instead, for a moment, and only where it must be.

Let $`a_i`$ be the larger of the two channels, as an absolute value, at the sample $`i`$. The gain that this sample needs is $`n_i = \min(1, 1/a_i)`$. If each were given just that, the peaks would be cut flat, which is a distortion. So the mix is made **5 ms** ahead ($`A = 220`$ samples), and

```math
m_i = \min_{0 \le j \le A} n_{i+j}, \qquad
r_i = \min\bigl(1,\; m_i,\; r_{i-1} + \rho\bigr), \qquad
G_i = \frac{1}{A + 1} \sum_{j=0}^{A} r_{i-j} .
```

$`m`$ is the least gain needed by any sample just ahead. $`r`$ falls with it at once, and comes back slowly, by $`\rho`$ a sample, which is the whole way in **1 s**. The average $`G`$ then turns every fall into a slope of 5 ms that ends as the peak arrives. Taking the least before smoothing is what makes it safe (Hämäläinen 2002): each of the $`r_{i-j}`$ in the average
has seen the sample $`i`$ coming, so none is above $`n_i`$, nor is their mean, and $`G_i a_i \le 1`$. Where nothing goes over, $`G = 1`$ and the sound passes untouched.

It hardly works unless something is raised. In 9 s of each of 64 songs, nine in ten never need it with the voice or the drums off. With the rest 6 dB up it is at work in 5 % of the time (median), and in half of the songs it never lowers the mix by more than 1.4 dB.

## While it plays

`mix.MixSource`, `mix.Stretches`, `gui/sounds.py`.

The song and its players are read in stretches of **4 s** by four threads, always the one that plays and the next, and the mix is made as it is heard. Three things had to be right:

- **In step.** A part taken away 23 ms out of step is not taken away at all. That is how far off the library that reads Ogg files can land when it jumps into the last page of one, so 441Hz jumps to the page before and reads on from there (`audio.go_to`).
- **Without clicks.** The gains are worked out every **20 ms**, and go in a straight line from one step to the next. A slider is heard a tenth of a second after it is moved, as so much sound is already on its way to the loudspeakers.
- **Without a gap.** From the *Whole song* to a mix, the song plays on until the mix is ready, and the mix begins where the song is by then. The window waits 51 ms for that (median of 16 songs, 71 at worst), and nothing is missed. Letting the song go first left 87 ms of silence.

After a click elsewhere, the first sound is there in 29 ms (median, 47 at worst). *Save WAV…* makes the same mix, but does not wait for anybody to hear it: a song of three minutes takes half a second. What is heard and what is written are the same.

## The bars

`mix.Loudness`.

Under each slider a bar shows how loud that part is in what is heard at this moment: its [stored level](parts.md#how-loud-each-part-plays), over 0.1 s, times the square of its gain. It is empty at **36 dB** below the loudness of the whole song and full at **12 dB** above it, since a part is now and then louder than the song is on the whole.

## Walks that mix parts

A [walk that mixes parts](mixed-walks.md#louder-and-softer-by-hand) adds up parts of several songs, and has no file of its own to start from. Its four lanes have sliders in the same panel, but are added up.

## Where it fails

- **What the separation got wrong stays.** With the voice off, a faint trace of the singer may remain, and a trace of a cymbal may go with the voice. It shows most in a solo, and least when a part is only turned down.
- **Two singers of the same weight are one lead.** In a duet *Sing the lead* takes both. And the backing voices are [less clean](instruments.md#lead-and-backing-voices) than a part, so something of the lead stays in them.
- **Somebody else may lead.** The slider of the lead follows [what the program heard](instruments.md#who-leads), which is right in 92 % of the beats of jazz records. Where it is wrong, the wrong player is turned down.
- **An orchestra has few sliders**, as most of it stays in [*What is left*](instruments.md#where-it-fails).

---

← [The notes of the parts](notes.md) · [Contents](index.md) · [Chords](chords.md) →
