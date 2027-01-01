[User guide](index.md) › Walks

# Walks

A walk is new music stitched from the library: it plays on from a moment of one song, then
**jumps** to a moment of another song that carries on what was playing, plays on there, jumps
again, and so on, for as long as you like. With short pieces it is a collage; with long ones,
something like a DJ moving between records. A **journey** walks to a chosen song, or through
points you click in the 3D view. A **song walk** has a form, as songs do: parts that come back. And with separated songs, a walk can
**mix parts**: the drums of one song, the bass of another and the voice of a third, or a trumpet over another song's piano, [together](#walks-that-mix-parts). Such a walk can be [shaped](shaping-walks.md): you say what should happen, and when, or which song it should be like.

The **Walks** layout (Ctrl+9) puts this panel beside the Timelines under the 3D view, so the walk's
pieces and junctions show as it plays.

Press **Play** for a walk from the chosen start (or **New walk** for another one). It is planned in
the background, half a minute ahead of where it plays; pausing, playing on and Space work as in the
player. The walk, the player and the Audition board never play together: starting one pauses the
others. While a walk plays, its piece is the program's playing song, so the 3D views, Timelines and
Meters follow it.

**Follow the walk** (beside **Keep**, on by default) makes the one-song views show the song the walk
is in: the Song panel, the Portraits panel (portrait, rhythm wheel, tapestry, key path) and Timelines'
*One song*, each with its playhead where the walk is in that song. They change song once a piece has
played for a second, so the briefest pieces of a *Collage* walk are skipped rather than flashed by.
Clicking a song (in Songs, the Map, the herbarium…) shows it instead until the next piece comes; Stop,
playing something else or unticking the box goes back to the focused song. A song longer than 2 000
beats is shown in the Song panel without its recurrence while followed (working it out would hold
up the walk); click the song to see it.

The walk's pieces are listed on the left and the controls are on the right; drag the divider
between them to share the width (the panel remembers it). Above the controls are **Play**, **Stop**, **New
walk**, **Keep** and **Follow the walk**; the options are in groups: **Songs**, **Walk** (start, length, journey and
waypoints, end), **Parts** ([mixing them](#walks-that-mix-parts)), **Form** (song walks), **Pieces** (the preset, with *Cuts* and *Jumps*), **Judge jumps
by** (what a jump must keep), **Sound** and **Steering** (momentum, key, bar, singers and quiet landings, with
*Palette* and *Anchor*). Only the controls that apply to the walk you have chosen are shown. The groups are stacked in one column, nested groups under their group;
scroll it (or drag the divider to give the strip more room) when they do not fit.

**Start**: *the playing moment* (in the player, on the decks or in a walk), *the focused song* (its
most typical moment), *the focused song's beginning* (from its very start, so the walk opens as a
song does), or *a sound state* (a long stretch of it). **Ctrl+click** in a 3D view starts a walk at
the moment clicked, or at the moment drawn nearest to the click. **Length**: endless (it goes on
while it plays) or 1 to 30 minutes.

**End**: *Anywhere* (where the length runs out), *At the focused song* (the walk is routed there
and ends a little after it arrives, whatever the length), or *End of a song* (chosen beside it; the
focused song by default, or with no song focused the one the walk starts in): the walk goes on freely until about half a minute before its length (at
once if endless), is then routed to the song's last 32 beats and plays on to the song's real end,
its fade included, as a song ends. The walk may last up to a minute longer than its length.

**Preset** sets the piece options at once (changing one makes it *Custom*):

| Preset | Sounds like |
|---|---|
| Collage | pieces of about half a second: a collage of many songs |
| Patchwork | pieces of about 2 s, each a continuation of what would have come next |
| Drift (default) | pieces of about 4 s, smoothed by the beats before the jump too |
| Wander | pieces of about 2 s, lightly smoothed: it moves around more |
| DJ | pieces of about 12 s, crossfaded over a beat, holding the key |

The score (*Judge jumps by*), planning ahead, the bar, *Singers finish* and quiet landings stay as you set them when you
change the preset, as momentum and the anchor do.

**Where it goes**: **Space** (the toolbar's or another: in *timbre* a walk stays with the
instruments, in *harmony* with the chords) and **Songs** (all songs, the checked ones, an artist or
an album).

**Pieces** (group; *Space*, *Songs* and *Other songs only* are in **Songs**):

- *Cuts*: **Length**, in seconds, how long pieces last: each piece is cut anywhere between half
  and twice this, where the jump joins best, so they come out about 15 % longer than it, typically.
  **Regularity** keeps them nearer the length, at some cost in how well they join (*off* by
  default).
  Each cut falls just before a beat's hit, so a piece enters on its own attack.
- *Jumps*: a jump is judged on both sides of the cut: **Look ahead**, what would have come next in
  the song being left against the candidate and its next beats; **Look back**, the beats just
  played against what precedes the candidate in its own song. More beats, smoother jumps.
- **Plan ahead** (*2 pieces* by default; *3 pieces*, or *off*): before each jump, the walk tries
  its best few on the next pieces too and takes the jump that leads on best, so a good jump does not
  land where every way on joins badly. Joins come out smoother; planning takes about five times as
  long (a new walk starts after a second or two).
- **Variety** picks among the best N jumps, weighted towards the best; **Seed** (with **New**)
  gives another walk, the same seed the same walk. **No repeats**: a song is not jumped to again
  within this many pieces (the song playing counts). A beat is never played twice, and a piece ends
  at its song's end or before silence. **Other songs only** never jumps within the song playing nor
  to another version of it.

**Judge jumps by** (group): what a jump must keep. A beat's measures fall into nine blocks
(*Spectrum*, *Harmony*, *Pitch*, *Bass*, *Timbre*, *Dynamics*, *Register*, *Percussion*,
*Modulation*), and a jump is judged on the blocks you weight, each as much as its weight (only the
weights' ratios matter; *off* leaves a block out). **Score** fills them in:

| Score | Keeps |
|---|---|
| *Present* (default) | the space's blocks, percussion counting 2.5 times: walks as they were before blocks were offered, near enough |
| *Present with Chords* | the same, and the chord that was due where the walk jumps (songs whose chords are known, below) |
| *The space's blocks* | the space's blocks, each alike |
| *Full Spectrum* | all nine blocks alike, whatever the space |
| *Rhythm Lock* | the beat and its drums: percussion, some dynamics, a little spectrum and harmony |
| *Harmonic Lock* | the chords and the line: harmony, pitch, bass, register |
| *Timbral Drift* | the colour of the sound: spectrum and timbre, some dynamics |
| *Dynamic Pulse* | the energy: dynamics, percussion and modulation |

**Chords**, the last weight, is off in the other scores. It makes jumps land on the chord that would have come next. It needs songs whose [chords have been heard](chords.md), or that are [separated](parts.md). If only some are, the walk leans towards them. Raise it for smoother harmony, or leave
it off for more surprise ([how it works](../how-it-works/walks.md#chords)).

Change any weight and the score shows *Custom* (or the score the weights match). *Present* and the
space's blocks follow the walk's **Space**: in *harmony* a jump is judged on harmony (with
percussion, under *Present*), in *all* on the nine. The space still gives the walk its sound states,
key and directions, whatever the weights. The weights are remembered.

**Sound** (group):

- **Tempo**: *Free*, every beat at its own length; or *Stretch*, every piece stretched (pitch kept)
  so its beats last the walk's **Beat** (by default the starting song's), folded by factors of two
  so a song felt at double tempo is not stretched twice as much. **Crossfade** at each jump, in
  milliseconds or in beats.

**Steering** (group; **Journey** and **Waypoints** are in **Walk**):

- **Momentum** prefers jumps that carry on in the direction the walk has been heading in the
  space, so it travels rather than circles.
- **Key** holds the key, as a song does: each piece ends before its key changes, and jumps land at
  most one step round the circle of fifths from the key the piece held (a major key and its relative
  minor count as one: C major with A minor, G major with E minor), so the walk modulates to
  neighbouring keys (C → G → D, or C → F) instead of cutting across them. *off* by default, on
  (100 %) in *DJ*; any strength holds the pieces, and a quarter is already enough for the jumps.
  Passages with no clear key (drums, noise, chromatic runs) join anything. While a walk holds its
  key, hovering over a piece in the list names its key (*Key: E♭ major / C minor*). Song walks hold
  it too.
- **Bar** (100 % by default) keeps the count going across jumps: after beat 2 of a bar, the walk lands on a beat 3, so
  your foot need not start again. Between songs whose bars differ in length it waits for the bar to end and lands on a first beat.
  Passages whose bar is not clear (free playing, lead-ins) join anything. The joins are a touch less smooth for it;
  *off* lets jumps land on any beat. Hover over a piece in the list to read which beat it starts on, and
  which was due if it is another. The bars are those of the
  [rhythm wheel](portraits.md#rhythm-wheel).
- **Singers finish** (*off* by default) lets singers finish: a walk leaves a song, and enters the next, where nobody is singing or where the singer takes a breath, and not in the middle of a word. About half of all jumps cut a singer off without it, and one in twenty at 100 %. The joins become a little rougher for it. It needs
  songs [separated into parts](parts.md). Those that are not can still be used, but nothing is known of their singers. In *Collage*, whose pieces last one beat, there is no room for a phrase, so it helps only in part. Hover over a piece in the list to read whether it cuts a singer off.
- **Palette** keeps the walk to a few sounds, as a song does: once it has played its **Size** in
  sound states, jumps into beats whose sounds it has not played yet cost more. *off* by default; at
  100 % a walk comes back to its sounds rather than collecting new ones. Size *auto* (the default)
  is as many states as the space's songs play (their median, shown beside it): about half of a
  space's states in most spaces, a quarter in a context space. Presets leave both as they are.
- **Quiet landings** (100 % by default): avoid landing where the music is far quieter than at the
  start, more than the walk's loudness correction (±12 dB) can make up, as in a quiet intro or a
  break. *off* lets such passages come as they are.
- **Anchor** prefers jumps near *the starting song*, *the focused song*, *a sound state* or *the
  waypoints*, so the walk does not drift away for good; it also keeps away from places it could not
  come back from smoothly.
- **Journey**: *None* or *Through the waypoints* (in order), then to the End's song if there is
  one. The walk is routed there with its own pieces (a Collage journey jumps about every half
  second, a DJ one about every 12 s), through other songs where that joins better than going straight
  there, and ends a little after it arrives (unless an End comes after), whatever the length. It is
  planned whole, so the strip
  shows the route at once; the status line counts the goals reached (and any given up: no way
  there).
- **Waypoints**: **Ctrl+Shift+click** in a 3D view adds one (the moment clicked, or the one drawn
  nearest); the views mark them with yellow diamonds joined in order. **Clear** forgets them. A
  journey passes within a few beats of each.

## Song walks

A free walk joins its pieces well, but nothing in it comes back, so after a minute or two it sounds
like a medley. A **song walk** has a **form**: parts that come back, as verses and choruses do.
Each part is the walk going on the first time it comes; when it comes back it replays what it
played, joined at the best place near its start. Choose the form in the **Form** group:

- **Free walk**: no form (an ordinary walk).
- **Flexible** (*A B x x C x x x*): A, then B, then twice whichever earlier part joins best, then C,
  then three more of the best. A return that would join badly brings the next new part early
  instead. This joins best.
- **Verse–chorus** (*A B A B C B*), **AABA**, **Rondo** (*A B A C A*): fixed forms. Some returns
  join less well, because the part must come when the form says.
- **From the start's song**: the form of the song the walk starts in (its sections found by the
  analysis), part lengths kept between 12 and 64 beats.
- **Custom…**: type the form in **Parts**: capital letters for parts (the same letter, the same
  part) and `x` for whichever earlier part joins best. After a letter you can give its length in
  beats (32 by default) and a tempo: `@96` (BPM), `@-10%` or `@+15%` (relative to the song's
  tempo), `@>80` (changing gradually over the part, here slowing to 80). Example:
  `A32 B24 x x C16@>90 x`. Mistakes are shown in red, and the status line says what is wrong.
  Tempos stretch the part's pieces (pitch kept), so a form with tempos makes the walk stretch.

The form sets the length and the way (**Length** and **Journey** are hidden for song walks). Choosing a form turns
the **Palette** on (100 %) if it was off, since a song keeps to a few sounds; later parts are also
drawn a little to the sounds earlier parts use, so the parts share sounds as a song's do. **Start**
works as for walks: from *the focused song's beginning*, the song's opening up to its first
section is played once as an **intro**. **End**: *Anywhere* fades the last 8 beats out; *At the
focused song* and *End of a song* finish with an **outro** that goes to that song's end and plays
it to its real end (with no song focused, the end of the song the walk starts in).

The walk is planned whole (a fraction of a second of one processor core; with an end song, a few
seconds more, and the first time longer, while the map of joins is prepared). The strip's **Part** column names each piece's part: *B2* is
part B's second time, in grey while the part goes on; *intro* and *outro* are not parts.
Right-click a piece and choose **Re-roll part B** to walk that part anew: everything before its
first time stays, and it changes wherever it comes back (*Re-roll from here* and *Remove* are off in
a song walk). The status line gives the form as it came out, the length, the worst return (a
junction) and the sounds each part uses, plus the share of a part's time in sounds no other part
uses (about 25 % in real songs). Recipes keep the form and the parts: a loaded song walk can still
have its parts re-rolled.

Journeys, endings and the anchor use a map of how the space's songs join. It is prepared the first time it
is needed, for each space, look back / ahead and score (about 7.5 s of one processor core for 160 songs,
more for larger libraries; the status line says so), and kept until you quit.

**Read as a song.** Once a walk or song walk has 64 audible beats, the status line ends with how it
reads as a song: its **repeats**, **stays** and **repeat length**, measured as the
[Statistics](statistics.md) panel measures songs, on the walk's beats in the order they play; and,
when the space's song statistics have been computed (by the Statistics panel or the Map's *Song
statistics*), where each falls among the space's songs: *Read as a song: repeats 0.12, more than in
92 % of the songs; stays 0.14, less than in 60 %; repeats last 33.0 beats, longer than in 100 %.*
Free walks tend to stay in a region more than most songs, with few repeats; a song walk's returns
are exact copies of its parts, so its repeats last longer than in nearly any song. It is read again
as the walk grows. See [How it works](../how-it-works/walks.md#walks-read-as-songs).

**The strip** lists the pieces: where each starts in the walk, its song, where in the song, its
beats (↔ when stretched) and its **junction** (how well it joins the piece before, on the blocks the
walk is judged by: 0 as the song itself goes on, 1 as far apart as two beats taken at random; a
typical candidate scores about 0.6) and its **seam** (how smooth the jump is on a fixed ruler, the
same whatever the walk is judged by: the share of the songs' own steps from one beat to the next
that are smaller than the jump. 50 % is as ordinary as a song's next beat, 99 % as rough as two
beats taken at random). The junction is comparable between walks judged by the same score; the
seam between any two walks ([How it works](../how-it-works/walks.md#the-seam)). The playing piece is in
bold; **Now** names it, with both. Double-click a piece to hear its song
from there in the player. Select pieces and right-click:

- **Re-roll from here**: another jump into this piece (never one tried there already), and the
  walk planned on from there; the pieces before it stay.
- **Remove**: the selected pieces go, the rest moves up (the junction after a removed piece shows
  "—", as that join was never judged).
- **Send to the decks**: the pieces on the Audition decks (up to six), cued at their starts.
- **Hear the original**: as double-click.

The sound stays on the playing piece if it is kept, else moves to what replaces it.

**Keep**:

- **Export as WAV…**: the walk as planned so far.
- **Save the recipe…** / **Load a recipe…**: a small file with the walk's pieces and options. A
  loaded walk plays exactly as it was (it is not planned on, unless you re-roll it). Songs are found
  again by their file even if the library was rebuilt; missing ones are left out and named. A
  recipe saved before walks had a length in seconds loads with its pieces as they were and its options converted
  (its pieces' median length, *Present*, planning ahead and quiet landings off); its *Threshold*
  has no counterpart now, and the status line says so.
- **Save a playlist of its songs…**: an M3U playlist of the songs used, in order.

The 3D views draw the walk as it plays: each piece along its song's path in that song's colour, a
dot where it starts, thin white links for its jumps (each view's **Walk** switch hides it). They
also draw the whole path of the song playing, as for any song in the player, and a paused walk
leaves both in place. **Stop** ends the walk: the views no longer draw it, and the song it was in
leaves the player, so its path goes too (unless you have played something else since). **Play** or
Ctrl+click then starts a new one.

## Walks that mix parts

An ordinary walk plays one song at a time, whole. With songs [separated into parts](parts.md), the **Parts** group makes a walk play the drums and the bass of different songs at once, with the **harmony** of a third (the chords under the tune: guitars, keyboards, strings) and the **tune** of a fourth. They share one
beat, and are chosen so that their chords and notes agree. **Mix parts** offers:

- **Off** (the default): walks as described above.
- **Patchwork of parts**: each part goes from song to song by itself, and they change at different moments. Up to four songs sound together, and you meet some eighteen in a minute.
- **Handover**: one song at a time; the next one comes in part by part, first its drums, then its bass, the rest and the voice. It stays closer to music as it was played, some six songs in a minute.

Songs can take part if they are separated and have steady bars of **four beats**. The status line says how many there are. A walk cannot start from a song in three-four time, for instance, and says so.

**Who plays** (patchwork) says who may carry the harmony and the tune. It appears once some song of the walk has its [instruments](parts.md#the-instruments) separated.

| | Harmony | Tune |
|---|---|---|
| **Four parts** (the default) | the rest of a song, whole | the voice |
| **Whoever leads** | the rest | singers, and any instrument where it leads its song: a saxophone, a guitar solo |
| **Piano and winds** | a piano alone | trumpets, low brass, saxophones, woodwinds |
| **Any instrument** | one guitar or keyboard at a time | singers, and any instrument where it leads |

**Choose…** opens a form with a tick for each part and instrument, for the **Harmony**, the **Tune** and the **Drums**, and says how many of the walk's songs have it. Several ticks in a column are alternatives: each piece takes whichever fits best. The form starts from your last choice and remembers your own. The walk always begins with its
song whole.

**Tempo** says whose beat they share:

- **The harmony's** (the default): the song that carries the harmony plays exactly as it was recorded, and the others follow its beats. When the harmony goes on to another song, the tempo moves to that song's, by a few per cent. In a handover it passes little by little.
- **The starting song's**: one steady tempo from start to end. Every song is laid on it, the starting one too.
- **Set to**: a steady tempo you give, in beats a minute.

Two limits say how far a piece may be bent to fit the others. The less you allow, the fewer songs fit:

- **Stretch by**: how much faster or slower than in its song a piece may be played, 12 % at first. With *The harmony's* tempo it also limits how far the tempo moves from one song to the next.
- **Change key by**: up to 2 semitones at first (3 at most; *not at all* plays everything in its own key). More finds better matches and changes the colour of a voice more. The drums are never moved.

**Alike sounds**, 30 % at first, is how much it counts that the songs sound alike: the more, the more the walk stays with one kind of music at a time. *off* takes whatever fits in chords and beat, a Baroque voice over a metal guitar included. To hold a whole walk to one kind of music, choose its **Songs**.

Two more say how a patchwork goes from song to song:

- **Few songs**, *off* at first: the more, the fewer songs the walk goes through, and the more often each comes back. At 70 % you meet about half as many, and begin to know the band. What plays together fits hardly less well.
- **Notes finish**, ticked at first: a piece of the harmony, the bass or the tune begins and ends where no long note is cut in two, if such a place fits as well. It shows once some song of the walk has its [finer notes](parts.md#finer-notes) read, and does nothing for the songs that have not.

**Fade out**, in *Walk*, lets the walk fade at its end over 2, 4, 8 or 16 bars. *Off*, as at first, it stops on its last beat. Records that fade take some 4 to 8 bars. It shows when the walk has a **Length**.

Press **New walk** to hear a change of options. Some of the other options keep their meaning:

- **Length** in *Cuts* is how long the bass and the tune stay with a song; the drums and the harmony stay twice as long (in a handover, it is how long a song stays, or up to twice that). It is remembered apart from that of the other walks, and is 8 s at first. Shorter pieces agree
  better in their chords; longer ones let you recognise the song. It can be given **in seconds** or **in beats**, four to a bar: in beats, the pieces hold the same amount of music whether the walk is slow or fast.
- **Pieces**, in a patchwork, says what that length means. *As long as they fit*, as at first: the length is an average. The bass and the tune stay with a song while its chords go along with the harmony, now for one bar, now for eight, and the tune often changes where a phrase ends. The harmony and the drums leave a song where another can best go on from it, after half to one and a half times their length: the harmony mostly at the end of a phrase, the drums often at the end of a section. *All alike*: every piece has the same length.
- **Start**, **Length** in *Walk*, **Songs**, **Variety**, **Seed** and **No repeats** work as in other walks. A walk with a length ends on the bar nearest to it. In a patchwork, **Start** also offers *Where the wishes fit best*, for a walk that you [shape](shaping-walks.md).

The options for walks of whole songs are hidden meanwhile: the journey and the end, the form, the preset, what jumps are judged by and the steering. The bar is always kept, and the loudness evened out.

**The lanes** take the place of the list of pieces: one for the drums, the bass, the rest and the voice, with a block for each piece in its song's colour. Where instruments may play, the last two are called *Harmony* and *Tune*, and each block says who plays it. A block shows the song, where in it the piece starts, and how many semitones it was moved (*+2*, *−1*). Under them
are the songs you are hearing, lane by lane.

- **Click** to play from there.
- **Zoom** with the **wheel**, as in the Timelines: what is under the pointer stays there. From a whole walk of an hour one gets down to single beats. **Drag** the lanes, or the ruler above them, to move along the walk; **Shift+wheel** does it too.
- **− + ↔**, in the corner beside the ruler, zoom as well: out, in, and all of the walk in sight. So does a **double-click** on the ruler. A walk with a set **Length** then stays whole when you make the panel wider or narrower, until you zoom in again.
- While the walk plays, the picture keeps up with it. Once you have moved it away from the playhead it stays where you put it.
- **Drag the lower edge** of a lane, and all four become higher or lower. In high lanes a long name goes on over several lines. Marks above them give way, and are scrolled. The height is remembered; a double-click on an edge goes back to lanes that fit by themselves.
- **Hover** over a piece to read who plays, how much faster or slower than recorded, and how well its chords agree with the others': 1 is best, and 0.6 is already good. Where a [section](shaping-walks.md#sections) comes back it also says what the piece repeats, such as *like at 0:20, when the section was there first: 72 % of its notes are the same*.
- **Right-click** a piece for:
  - **Hear the original**: its song, whole, from there.
  - **Send to a deck**: its song on the Audition board.
  - **Another piece here** (patchwork): another song for this lane and this place, by the same wishes. Nothing else changes, the beats included. Choose it again for yet another. The song the walk starts with stays.
  - **Remove this piece**: the lane is silent for as long as the piece would last.

  The last two cannot be undone, so save the recipe first if you like what you have.

**Mixer**, beside *Keep*, opens the [Mixer](mixer.md#the-lanes-of-a-walk) with a slider for each lane, to hear it softer, louder, off or alone while the walk plays. A lane that is off is pale in the picture. Every walk begins with all of them at full.

The 3D views, the Meters and *Follow the walk* show the song that carries the **harmony**. In [Timelines](timelines.md), *The walk* shows all four. **Keep** works as for other walks, and *Export as WAV…* writes the lanes as they are set in the Mixer; a loaded recipe plays exactly as it was, with the marks it was shaped by, and its pieces can be removed but not changed for others.

**Add a wish…** and **Like a song…**, above the lanes of a patchwork, are for [shaping it](shaping-walks.md): a key, chords, a tempo, who plays from when on, and sections that come back.

[How it works](../how-it-works/mixed-walks.md) explains how the pieces are chosen and fitted together, and where it fails.

---

← [Shadow](shadow.md) · [Contents](index.md) · [Shaping a walk](shaping-walks.md) →
