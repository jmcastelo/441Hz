[User guide](index.md) › Timelines

# Timelines

Measures, components and states against time, on one time axis with the playhead (white line,
shown when the song is the one loaded in the player, playing or paused). A dashed orange **cursor**
follows the mouse across all tracks, and the time under it is shown next to the title (with
several songs shown as rows: also which song, and, in % or aligned time, its own time there). **Click** anywhere to play from that moment; scroll over a track to zoom in time,
drag to move (within the song: zooming out stops when all of it shows).

**One song, several tracks** (the focused song, or the first checked one; during a walk with
*Follow the walk* on, the song the walk plays).
Tracks are stacked under each other:

- curves: the sixteen single measures (register with its axis in note names, brightness and
  modulation rate in hertz, modulation depth in percent), the **tune** and the **bass note** (below), the first four
  components of any space, **novelty** (as in
  the Song panel, with a fixed 10 s scale) and **speed** (how fast the song moves through the
  current space);
- images: the **spectrogram** (level per frequency band), **harmony** (one row per pitch class,
  C to B), **timbre** and **spectral shape**; and pitch over octaves, one row per semitone from C1
  to B7 (like a piano roll): **pitch energy** (the level of each semitone, overtones included) and
  **notes** (the notes estimated from it; see [How it works](../how-it-works/analysis.md#frames)), plus the
  **pitch** measure (each note's share of the beat's notes) and **bass** (one row per pitch class);
- for songs [separated into parts](parts.md): **who plays**, a row for the voice, the rest, the bass and the drums, each in its own colour and brighter where it is louder, and
  each part's level as a curve, in dB beside the song's own loudness and all on one scale (under the dashed line, at −30 dB, it does not play). With one song shown that was separated into its [instruments](parts.md#the-instruments), *who plays* has a row for each of them too, under the rest, and hovering names it.
  If a song has only its four parts, the *voice* may also be an instrument that leads like one, such as a trumpet;
- the **river** of the band and its **shares**, **question and answer**, and the **painted score** (all below), for the same songs;
- the **chords** (below), for songs whose chords have been heard, or that are separated;
- the **sound states** strip, and the **form**: the song's parts that come back as lettered bands, as
  in the [Song panel](components-and-song.md#song) (hover names the part and which time it plays;
  **Shift+click** two parts to put them on the Audition decks).

**Tune and bass note** are lines of notes, drawn as steps on an axis in note names and broken where there is none.

- The *tune* is the pitch of the voice or the lead instrument, and the *bass note* that of the bass.
- In a song [separated into parts](parts.md) the tune follows the voice alone and stops when it does, and the bass note follows the bass. They are right in some 86 % and 91 % of the beats.
- If it was separated into its [instruments](parts.md#the-instruments) too, the tune follows **whoever leads**: the singer, and where nobody sings the trumpet, the saxophone, the guitar or the piano that carries it. Hover the track to read who does. In solos written down by others it is right in some 81 % of the beats. It follows a bass solo too. In a drum solo it breaks, as there is no tune, and the mouse says *drum solo*.
- If a network has read its [notes](parts.md#finer-notes) as well, the tune of an instrument is the **highest of its notes**, which is much better for a piano or a guitar that plays chords under its own tune. The line under the tracks says so: *tune of the instruments read by Dettato*. **Finer notes**, above the tracks, takes it away to compare. A singer has the same line either way.
- In other songs, and in those where a voice or a bass hardly plays, they are read from the whole mix. The tune is then right a little more often than not: it can slip to the accompaniment, and does not know whether anyone sings. The bass note is right in some 83 % of the beats.

How it works explains [both](../how-it-works/parts.md#the-tune-and-the-bass-note), and [who leads](../how-it-works/instruments.md#who-leads).

**The river** draws the whole band as one stream of many colours, for a song separated into its parts. Each part or instrument is a band of colour **as wide as it is loud**, one upon another, so you see at a glance who fills the sound, who comes in and who leaves. The drums and the bass lie at the foot, those who sing or lead at the top, in the same order in every song.

- *River* is as wide as the band is loud: it narrows in a quiet verse and swells in the chorus.
- *Shares* always fills the height, and shows how the sound is shared out whatever its loudness: a voice alone is all green, however softly it sings.
- The names stand in the streams where there is room, and the others are named beside the track. Hover to read who it is, how loud, and how much of the band: *Saxophone, −4 dB, 51 % of the band*.
- Zoom in to see who enters on which beat.

The preset *River* puts in both, with the form. A walk has a river too, of the four parts, and one that [mixes parts](walks.md#walks-that-mix-parts) of every instrument you hear in it. To compare the rivers of several songs, choose *One track, several songs* (below). The colours are the same in every picture of the program: a saxophone is red here, in *who plays*, in its [portrait](portraits.md#who-leads) and in [what comes back](components-and-song.md#what-comes-back).

**Question and answer** shows two sides of the band that take turns, as a singer and the trumpet that replies. One side stands on a line and the other hangs from it, each part as wide as it is loud. Where one side grows loud as the other falls silent the colours are **bright**; where they play on together, or have nothing to do with each other, they are dim.

- **The program proposes the sides**: the parts that take turns most, without the drums, which play nearly all the time. The line under the tracks says how much: *sides proposed by the program: they take turns in 88 % of the song*. If two sides hardly do, *No clear turns* stands in the corner.
- **Sides… ▾**, beside the presets, opens a form with a row for each part: **Above** the line, **Below** it, or **Out**. The picture follows at once, and the form says how much of the song the two sides take turns in. The choice is kept for that song until you close the program; **Auto** goes back to the proposal.
- Hover to read who it is, how loud, and whether they are taking turns there.

Only loudness is compared. So a band that plays between the lines of a verse counts as an answer, and two melodies that go on at the same time do not. To find the songs with the most of it, sort [Statistics](statistics.md#the-columns) by **Turns**. The preset *Question and answer* puts the river and the form under it, to see who else plays.

**The painted score** draws the notes of the bass, the voice and the instruments, each in its colour, as on the roll of a player piano. Time goes to the right, high notes are high, with a line at each C, and a long note is a long bar. Whoever [leads](portraits.md#who-leads) is **bright and thick**, and the others are dim behind, the dimmer the softer they play. The drums have no notes, so they are not in it. If a song has [backing voices](parts.md#the-instruments) and its notes have been read since, they are a part of their own, in a duller green than the lead.

- **Finer notes** is there if a network has read the [notes](parts.md#finer-notes) of a song you see. Each note then lasts as long as it is played, and one that is struck again starts again. Without the tick you see 441Hz's own notes. The line under the tracks says who read them.
- **Less sure notes**, beside it, are those of which the network is less than 50 % sure; about half of them are right. *Outlined* draws them hollow, where there is room, so zoom in; *Like the others* fills them; *Left out* leaves the score to the surer ones.
- 441Hz's own notes have one step a beat while the whole song is in sight. **Zoom in**, to some 80 beats or fewer, and there are four, enough for most of a solo.
- The row of **ticks** above the tracks chooses whose notes are drawn: **All**, or some of the parts, each with how much of the song it has a note in. **Who leads** alone leaves the tune, passing from one to another. The choice stays for the next song.
- Hover a note to read it: *Saxophone, E♭4, −4 dB, leads*, and with the finer notes also how sure it is, as *84 % sure*.

Do not play from it. The notes are guessed from the sound. With the finer ones the piano, the bass and a solo are mostly right, and a distorted guitar much less. Of 441Hz's own a bass line or a tune is mostly right, but among the notes of chords three to five in ten are wrong, the fastest notes of a solo are missing, and a note struck again and again looks like one long note. The preset *Painted score* puts the chords and the form under it.

A walk has neither of these two. For several songs, choose *One track, several songs* (below). How they are made is in How it works: [question and answer](../how-it-works/parts.md#question-and-answer) and [the painted score](../how-it-works/parts.md#the-painted-score).

**Chords** (per beat) are read from what the program has of a song. **Hear the chords…** in the [Library window](library.md#work-on-your-songs) lets one or two networks listen to it, separated or not, and gives the better reading ([Chords](chords.md)). Without that, a [separated](parts.md) song has its chords read from
the notes of its parts. The line under the tracks says which it was. They are drawn as a band whose

- **colour** is the chord's place on the circle of fifths, as in the [portraits](portraits.md#portrait): chords that share notes have near colours. A minor chord has the colour of its relative major, darker: C major and A minor are both red;
- **height** is how sure the program is. Above the dashed line, 50 %, a chord is more likely right than wrong;
- **name** shows where there is room, so zoom in to read it: *F* is F major, *Am* is A minor. Hovering always tells the chord and how sure it is, also of the low, nameless ones.

A song that has been listened to has four more names. Each is a major or a minor chord with something to it:

| Name | What it is | How it often sounds |
|---|---|---|
| *C7* | C major with a minor seventh, the note two semitones under the C above | restless, about to move on; the chord of the blues |
| *Cm7* | C minor with the same note | softer than C minor |
| *Cmaj7* | C major with a major seventh, the note one semitone under that C | mellow, a little dreamy |
| *Cdim* | C minor with its fifth lowered (a *diminished* chord) | tense |

- They keep the colour of the plain chord. Where the whole name does not fit, a **thin line along the foot** of the band says that there is more to the chord than its colour, or than the short name over it.
- One is named only when it is more likely than the plain chord alone. Even so, about half of these names are wrong, while the plain chord under them is right more often.
- Hovering gives both: *C7: C major with a minor seventh, 62 % sure (C major, 90 %)*. The height of the band is the second number.

**Lowest notes**, among the controls above the tracks, writes the note under a chord where it is not the one that the chord is named after:

- *C/E* is C major with E in the bass, *C over E*. It is the same chord on another foot, and often a step of a bass line that climbs or falls;
- where only the bass moves while the chord stays, the new note stands alone: *C*, then */B*, then */G*. Written so, */C* says that the bass is back on C;
- hovering says it in words: *C/E: C major over E, 63 % sure (C major, 90 %)*.

In pop and rock about four in five of them are right, and more than half of those there are go untold. In songs full of sevenths, such as most jazz, none are written, because the bass walks about under the chord there. The option shows only when the chords in view have such notes. They are heard with *Better*; a song that was
heard before 28 December 2026 has to be [heard again](chords.md#hearing-the-chords) for them.

Any other chord takes the name of the nearest. Expect tall bands and few sevenths in pop and rock, tall ones full of sevenths in bossa nova, and low ones in fast or free jazz and in solo piano ([How it works](../how-it-works/chords.md)). A gap is a passage without
a chord. If the track says that the notes of the parts have not been read yet, that is being done in the background; it fills in by itself.

**Add track** adds one, from the groups *Sound*, *Pitch*, *Dynamics and texture*, *Percussion* (the
groove as an image, a row per eighth of the beat; the percussive timbre; loudness, share and
activity), *Modulation* (the modulation spectrum as an image: six bands from the bass at the bottom
to the treble at the top, each a stack of five rates, 1.5–3 Hz at its bottom to 24–48 Hz at its
top; hover names the band and the rate; and its depth and rate as curves), *Parts*, *Current space*
(its components, novelty, speed, and **Repeats** and **Stays**: how much the song loops and how much
it stays in one sound over the 64 beats around each moment, on a fixed 0–1 scale, per beat only;
see [How it works](../how-it-works/inside-one-song.md#along-the-song))
and one per space; drag tracks in the list to reorder them; **Remove** or Delete takes one
away. **Preset** puts in a ready arrangement (*Song*: spectrogram, states, form, novelty; *Dynamics*;
*Variation*; *Pitch*: pitch energy, notes, tune, bass note, bass, register; *Chords*: chords, bass note, tune, form; *Harmony*; *Timbre*; *Modulation*:
the spectrum, depth and rate; *Parts*; *River*; *Question and answer*; *Painted score*; *Components*); **Save…** keeps the current one under a name.
Tracks added from *Current space* follow the toolbar's space (the list names the space in use).
The tracks and every setting of the panel are kept between sessions.

**One track, several songs** compares the songs checked in the Songs panel (up to 12; the focused
one, if checked, comes first and is the *reference*).

- **Track** chooses what is compared: any track that *One song* has, but for the components of other spaces. The list has the groups of **Add track**, and opens at the group of the track you see. Click a group to open it, or type a few letters: *mod* leaves the three tracks of modulation.
- **Display**, for curves: *Overlay* draws one curve per song, in the song colours (the reference thicker, with
  a legend); *Rows* stacks the songs as rows of an image. Everything else is always in rows, and then there is no such choice.
- **Time**: *Seconds*; *% of each song*, so beginnings and endings line up; or *Aligned to the
  reference*: every song's time is mapped onto the reference song's by the same alignment as
  [Compare two songs](across-songs.md#compare-two-songs), so matching moments line up, e.g. the choruses of two
  versions of a song. Where a song has no counterpart, its row is left empty.
- Clicking a row plays that song at the matching moment; in *Overlay*, a click plays the playing
  song if it is among them, else the reference.

The **image tracks**, such as the spectrogram, the notes or harmony, have a row for each song too, on one axis.

- All the songs share **one scale of colours**, shown at the right, so the same colour is the same value in every row. A recording made louder looks brighter than an old, quiet one.
- What the rows of an image are is named at its right, where there is room: notes, frequencies, bands. Hover to read the song, the time in it, the row and its value: *A♭4, 0.62*.
- **Per frame** and **Smoothing** (below) work here as for one song. The first time, a few songs per frame take some seconds.

The **pictures of the band** are the tracks described above, one under the other on one axis, for songs [separated into parts](parts.md). So you see at which moment two takes of a tune part ways, or in what order three bands let their soloists play.

- Every song has its own instruments in its row. Their colours are the same in all the rows, and are named on the right. Hover to read the song, the time in it, who is there and how loud.
- *Aligned to the reference* suits two recordings of the same tune best: their notes lie one above the other, and where they do not, the players do something else. A stretch that one take plays longer is squeezed, and one that it plays shorter is drawn out.
- In the *painted score* all songs have the same range of notes, so a note is as high in one row as in the next. The **ticks** choose whose notes are drawn, in all of them at once. **Finer notes** also works on all, but only for the songs that have them.
- *Question and answer* has for each song the sides that the program proposes, or those that you chose for it in *One song, several tracks*.
- In the *river* the loudest moment of each song fills its row, so the rows do not say which song is the louder.
- A song that is not separated, or whose notes have not been read, says so in its row.

With two to five songs the rows are high enough for names and notes; with twelve the *Shares* still read well. [Side by side](side-by-side.md) shows the same pictures in small frames, every song as wide as the others, beside its portrait and its wheels.

**The walk** shows the walk (or song walk) of the [Walks](walks.md#walks) panel on its own clock, as it is
planned (an endless walk's timeline grows as it plays). It has its own track list, kept apart from
*One song*'s:

- every song track: each piece's stretch of its song, laid end to end (a stretched piece squeezed
  to the time it plays); **novelty**, **speed**, **Repeats** and **Stays** are computed on the walk itself, so they show
  how much the sound moves at each jump and whether the walk loops or lingers; **form** shows where in its song's form each piece comes
  from;
- tracks only a walk has (the *Walk* group of **Add track**): **Songs** (a band per piece in its
  song's colour), **Parts** (a song walk's parts: *B2* is part B's second time; a letter's colour as in
  the form), **Junctions** (a
  stem at each jump, as tall as its junction: lower joins better; a song walk's returns in orange),
  **Groove change** (how much the rhythm inside the beat changes across each jump), **Palette**
  (how many sound states the walk has played so far: it flattens when the palette holds), **Tempo**
  (the beats per minute each piece plays at) and **Gain** (each piece's loudness correction).

The *Walk* preset puts in Songs, Parts, Junctions, the spectrogram, states and novelty. The playhead
follows the walk; the cursor names the piece's song, the time in it and its part; a click plays the
walk from there. The walk must be in the toolbar's space. **Per frame**, each piece is analysed on
its own, in the background (a few seconds for a song walk; "analysing the pieces (n of m ready)…"
shows meanwhile): until then a piece shows its per-beat values, and is blank in images.

A walk that [mixes parts](walks.md#walks-that-mix-parts) is shown as it sounds. The preset *Walk of mixed parts* puts in the tracks that say most about it:

- **Songs** has a row for each lane, in the colours of the songs; the cursor names the song under it, who plays there and the moment in it.
- **Tune**, **Bass note** and the levels come from whoever plays in each lane, a singer or an instrument, in the key and as loud as you hear them.
- **Who plays**, the *River* and the *Shares* have a row or a stream for every part and instrument that is heard in the walk.
- **Chords** are those that sound together. Low bands mean that the program is unsure, often because the parts disagree.
- **Junctions** tell, for each piece, how far its chords are from agreeing with the others' (lower is better).
- The spectrogram, the measures, the sound states, novelty and speed are read from the walk's own sound, which is analysed in the background (some 4 s for each minute; "analysing the sound of the walk…" shows meanwhile). **Form** is that of the song that carries the harmony.

**Resolution**: *Per beat* uses the stored values (one per beat, instant). *Per frame* gives about
43 values a second: the song's audio is analysed again in the background (about 0.8 s of one
processor core per minute of music, a few seconds a song; "analysing the audio for per-frame values…" shows meanwhile). Spectrograms then show 128 bands instead of 64,
and pitch energy and notes show every note, however short.
States, form, novelty and chords stay per beat. The tune and the bass note of a separated song come about a second after the rest.

**Smoothing** averages over the given number of seconds (not the states, the form or the chords). **Follow playhead** keeps
a window of the chosen width (default 30 s) centred on the playhead.

**Save image…** writes what you see, in any of the three modes, as a PNG image or, ending the name in *.svg*, as an SVG drawing.

- It has the title, the names and the colours, but neither the playhead nor the line that follows the mouse.
- It shows the stretch of time in sight, in the shape that the panel has. For a larger picture make the panel larger first, in [a window of its own](window.md).
- An image has twice the pixels of the screen, so it stays sharp in a document or in print. A drawing can be enlarged as much as you like, though the images in it, such as a spectrogram, keep their pixels.

**3D surface** opens the *3D surface* panel: the song as a landscape you can turn around, with the
playhead running across it. **Show** at the top of that panel picks what it is: *Spectrogram*,
*Harmony*, *Timbre*, *Spectral shape*, *Pitch energy* or *Notes* (these two with the octaves'
Cs named along their edge). It follows the song and the resolution of the timelines;
in *several songs* mode it shows the reference song.

---

← [Components and Song](components-and-song.md) · [Contents](index.md) · [Meters](meters.md) →
