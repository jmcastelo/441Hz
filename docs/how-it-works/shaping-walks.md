[How it works](index.md) › Shaping a walk

# Shaping a walk

A [walk that mixes parts](mixed-walks.md) chooses well what sounds together, but left to itself it leads nowhere. It is as loud at the end as at the beginning, nobody ever rests, and no chorus comes back. What makes a song of a row of good moments is that things *happen* in it, at a certain time: the band joins in, the key changes, the refrain returns.

So one can say what should happen, and when. Such a wish is a **mark** on the walk's axis of time: from here on in G major, from here on faster, from here on nobody at the drums. Marks can be placed by hand. They can also be written by the program, from a song that does what one would like the walk to do. Either way the walk plays pieces of other songs, chosen so that the marks come true as far as the library allows.

The marks are in `wishes.py`, and how the planner goes by them in `parts_wishes.py`, which `parts_walk.py` asks before each piece. They are made and seen in the strip above the walk's lanes ([Shaping a walk](../user-guide/shaping-walks.md) in the user guide), and the recipe of a walk keeps them. All of this belongs to the *Patchwork of parts*. In a handover a whole song passes to the next, and little is left to wish for. The trials behind the choices are in
[New ideas §13.22](../new-ideas/instruments.md#1322-spike-walks-one-can-shape), and the plan in [M57](../gui-plan/m57.md).

Musical mosaicing (Zils & Pachet 2001) also chooses recorded pieces by what they should be and by how they join. There the targets are wanted for every moment of a piece of music. Here one may ask for one thing at one moment, and leave the rest to the walk.

*Measured on* the 277 songs that were separated at the end of December 2026, and the counts of songs, chords and rounds on the 355 of 1 January 2027, all on the development PC (an i5-14600K). The *agreement* of two passages is that of their [chords](mixed-walks.md#the-chords): 1 is best, and 0.6 is already good.

## What can be asked for

`wishes.Row`, `Mark`.

Marks stand in rows, one for each thing that can be asked. A mark holds until the next one of its row. Before the first, and after a mark that says *free*, the walk does as it likes.

| Row | A mark says | Of whom |
|---|---|---|
| **Sections** | a letter; one that was there before comes back | the walk |
| **Key** | one of twelve, a major key with its relative minor; or so many semitones from the one before | the walk |
| **Chords** | a round that repeats until the next mark | the walk |
| **Tempo** | 40 to 240 beats a minute | the walk |
| **Loudness** | −20 to +6 dB beside what is usual | the walk, or a lane |
| **How busy** | 0 to 100 %: a rank, from the calmest to the busiest places of that part | a lane |
| **Who plays** | a part, an instrument, several of them as alternatives, or *nobody* | a lane |

The three numbers can **glide** to the next mark. With $`x_1`$ at $`t_1`$ and $`x_2`$ at $`t_2`$, loudness and *how busy* go along a straight line, and the tempo by equal ratios, so that half-way between 80 and 125 it is at 100:

```math
x(t) = x_1 \left( \frac{x_2}{x_1} \right)^{s}, \qquad s = \frac{t - t_1}{t_2 - t_1} .
```

In a walk of a set length a mark keeps its **share** of it: what stands at 40 % stays there when three minutes become five. In an endless walk it keeps its time.

## What a wish is worth

`parts_wishes.Guide`; **Follow the wishes** in the strip.

Every piece of the walk is the best of some thousand candidates, by [what it is worth](mixed-walks.md#the-chords): how well its chords and notes agree, less what it costs to stretch or move it. A wish is one more term in that sum. It is therefore weighed and not obeyed: a piece that is a little slower than asked for but fits much better may still win.

With $`f`$ for *Follow the wishes*, from 0 to 1, a candidate of $`n`$ beats gains $`2f\,w`$, where $`w`$ is the sum of

```math
w_{\text{key}} = 0.4\, k, \qquad
w_{\text{chords}} = a, \qquad
w_{\text{tempo}} = -0.4\, \frac{\lvert \log_2 (d / d_0) \rvert}{\log_2 1.12}, \qquad
w_{\text{busy}} = -0.3\, \lvert q - q_0 \rvert, \qquad
w_{\text{loud}} = -0.04\, \max\bigl( 0,\ \sigma\, (l_0 - l) \bigr) .
```

- $`k`$ is the share of its chords that belong to the key asked for: the six common triads, which are C, F, G, Dm, Em and Am for C major or A minor.
- $`a`$ is the agreement of its chords with [those asked for](#chords-that-are-asked-for).
- $`d`$ is the mean length of its beats and $`d_0`$ the one asked for. Like everywhere in these walks, 12 % is the unit: a piece that is so much too slow or too fast loses 0.4.
- $`q`$ is how busy it is: the share of all places of four bars, wherever that part plays in the walk's songs, in which it begins fewer notes a beat (for the drums, hits). $`q_0`$ is the rank asked for. A rank is used because six notes a beat are nothing for a drummer and very much for a bass.
- $`l`$ is how loud the place is beside its own song, in dB, and $`l_0`$ how loud it is to be; $`\sigma`$ is −1 where it is to be softer than usual and +1 where louder. So a place that is softer than a soft one asked for loses nothing. As few places lie far from their song's loudness, no more than 6 dB below and 2 dB above it are asked of them.

At the **50 %** that *Follow the wishes* has at first, $`2f = 1`$ and the weights are the ones above, which were tried first. At 100 % they are doubled. At 0 nobody looks for places that fit the marks: only the orders below are left, and lanes that are turned up or down.

The key, the chords and the tempo are asked of the **harmony** alone. The bass and the tune are chosen to agree with it, so they follow by themselves.

**What one gets.** Walks of three minutes from 44 songs, at 50 %:

| Asked for | Got | Without asking |
|---|---|---|
| The starting song's key, after a minute a fifth up, after another a tone up | 83, 85 and 76 % of the chords inside it | 57, 25 and 24 % |
| A tempo that rises by 20 % | +10 % half-way, +18 % at the end | +2 %, +4 % |
| From half-way on, 30 % faster or slower | within 1 % of it | |
| The bass busy 20 %, then 80 % | 30, then 62 | 47, then 41 |
| The tune likewise | 31, then 58 | 41, then 38 |
| The drums likewise | 24, then 77 | 50, then 44 |

All of them at once give nearly the same, and the lanes agree no worse than in a walk without wishes. With a key they agree better (the bass 0.74 instead of 0.67, the tune 0.64 instead of 0.56), since music that stays in one key has more in common.

**Loud and soft are two things.** A verse that is merely turned down sounds like a loud passage heard through a door. So the places are chosen first, soft ones for soft marks, and only what they lack is then turned up or down. How much each decibel should weigh was tried with 10 dB softer asked for in one walk, and 4 dB louder in another:

| Weight of a decibel | 0 | 0.01 | 0.02 | **0.04** | 0.08 |
|---|---|---|---|---|---|
| Where soft was asked for: dB beside their own songs | −0.1 | −1.6 | −2.7 | **−4.8** | −6.4 |
| Where loud | −0.3 | 0.4 | 0.9 | **1.4** | 1.7 |
| Agreement of the bass, where soft | 0.71 | 0.72 | 0.71 | **0.72** | 0.63 |

A piece is raised by no more than [any other](mixed-walks.md#levels), 10 dB, or one would hear what the separation left of the others in it.

**When a mark is not met** the strip says so, by plain limits: less than **60 %** of the harmony's chords lie in the key, or less than **half** of it is on the chords; the tempo is more than **6 %** off; the pieces are calmer or busier by more than **25** points, or softer by more than **3 dB**. Of the keys above, that was so in 5 walks of 44 for the first two and in 8 for the third.

## What is always done

Some wishes are orders, because half of them would be nothing.

- **Nobody.** A lane that is to rest, rests. If it is the harmony, a piece is chosen for it all the same, and not heard: the others need its chords to agree with, and the walk needs its beats.
- **Sections** begin where their marks are, and come back (below).
- **A steady tempo.** With [*The starting song's* tempo or a set one](mixed-walks.md#the-beat-they-share) the walk makes its own beats, so they can simply go as asked. But songs must be able to follow, so the tempo goes only as far as **five** songs of the walk can carry the harmony at it, stretched as far as the options allow. In the library that is from 74 to 210 beats a minute. In the first attempt there was no such limit, and walks at 60 or 200 soon came to a dead end.

**Who plays** lies between the two. If somebody who was asked for has a piece that can be used there, they play, whatever it is worth beside the others. If not, the walk chooses as the options say, and the mark tells why: *Trumpet that leads: in no song of this walk*.

**A solo with its own harmony.** An instrument [takes the tune only where it leads its song](mixed-walks.md#who-plays), and a solo is made for the chords under it, so over another song's harmony it seldom fits well. A mark for the tune can therefore ask that it *brings the harmony of its own song*. The harmony's piece is then one in which that instrument leads, and the lane of the tune rests, since the solo is in that piece already. One trades a solo beside its chords for a rougher change to it:

| | Agreement of the solo with another song's harmony | The harmony goes on from what was before: another song's | its own |
|---|---|---|---|
| Electric guitar | 0.56 | 0.80 | 0.74 |
| Piano | 0.46 | 0.80 | 0.64 |
| Saxophone | 0.37 | 0.81 | 0.51 |
| Trumpet | 0.35 | 0.78 | 0.43 |

Which is better is a matter of taste, so it is a tick.

## On which beat a mark falls

`Guide.room`, `Guide.fitted`, `Guide.settle`.

A change in the middle of a piece would be heard as a fault, and one in the middle of a bar too. So a mark falls **on a bar, with a new piece**. Where something changes at once for a lane, its piece ends there, and if less than one and a half lengths are left before that, they are shared between two pieces of like size rather than leaving a stump. Glides cut nothing.

*When* that bar comes is not known beforehand if the beat is [that of the harmony's songs](mixed-walks.md#the-beat-they-share): how many beats there are to minute 1:30 depends on songs that are not chosen yet. So the harmony decides. Its piece ends on the bar nearest to the mark, for which it may play up to two bars longer than meant. The other lanes, planned after it, change on the same bar. Marks fall 0.5 s from where they were set, on average, and 1.7 s at the most, and the strip then shows them where they fell.

If the tempo jumps further than pieces may be stretched, the mark is a wall: no lane plays across it.

## Chords that are asked for

`written_chords.py`, `wished_chords.py`; the row *Chords*.

A round of chords is what one hums along to: four bars, and then the same four again. It is written as one reads it in a songbook. `C G Am F` is a chord for each bar, `C | Am F | G` divides the second bar, and a dash is a bar in which anything may sound. What is written repeats until the next mark. Since the songs are compared by their [plain chords](chords.md#what-a-chord-is), `G7` can be written and counts as G.

**In which key.** Everything is written as if in C major or A minor, so that a round looks the same wherever it sounds. The row *Key* says where that is. Without it the walk looks once for the key that suits. For each of the twelve, let $`s_h`$ be how well the **ten** songs that do it best play the round with its home on $`h`$, each at its best four bars, moved by as many semitones as the options allow. Let $`k_h`$ be the share of the last 16 bars played that lies in that key. The home is

```math
h^{*} = \arg\max_h \bigl( s_h + 0.1\, k_h \bigr) .
```

Between keys $`s_h`$ differs little, as songs can be moved, so the second term mostly decides: the walk goes to a near key rather than a far one. All chords of the row sound in that key, or a verse and its chorus would no longer belong together.

**How the harmony follows.** Its next piece is compared with the chords asked for, both as a whole ($`a`$ above, by the same formula as for two passages) and in its first beats, where an ordinary piece is compared with the chords that were due in the song that ends. And three things change:

- **Pieces become shorter.** Few songs play a given round for eight bars on end: the best place in the library has 53 to 60 % of it for eight bars, 70 % for four and 87 % for two. So a piece that was to last $`n`$ beats may be halved, and halved again, down to **two bars**. A piece of $`n'`$ beats loses $`0.1 \log_2 (n / n')`$, so it must come nearer by more than 0.1 for each halving.
- **The same song may play on.** A song that has the round has it more than once. To go on with it is even worth **0.25**, as every two or four bars another song would be a little better: without this bonus the harmony changed songs 8.7 times a minute, and with it 6.0 times, while it is on the chords as often.
- **No song is left out** because it was heard lately.

Walks of 170 s from 11 songs, with one round from 20 s on and another from 95 s, for six pairs of rounds:

| | Not asked | At 50 % | At 100 % |
|---|---|---|---|
| The harmony is on the chord asked for | 5 % | 74 % | 90 % |
| Agreement of the bass | 0.68 | 0.69 | 0.65 |
| Agreement of the tune | 0.56 | 0.56 | 0.53 |
| Beats in a piece of the harmony | 32 | 16 | 11 |

Chords taken from two sections of a song are harder (66 %, and 83 at full strength), and four chords drawn at random much harder (49 and 70 %). Music keeps to some paths, and the library has recorded these.

Moving songs by up to 2 semitones is enough. With at most 0, 1, 2, 4 or 6 semitones, 69, 74, 75, 77 and 78 % of the harmony are on the chords.

### Rounds that are there already

`analysis/song_rounds.py`.

Who does not want to write chords can choose from those of the library. A **round** is two, four or eight bars whose chords come twice running, each bar with the chord that fills most of it. Its key and where it begins say little, as C F in C major is G C in F major. So rounds that differ only in that count as one. It is written in C major or A minor, whichever leaves most chords inside the key, from its home chord on. The 355 songs have 250 rounds, 62 of them in two songs or more: `C F` in 54, `C C F F` in 23, `Am E` in 18.

The chords of a whole **section** of a song are written by the half bar. What repeats after 1, 2, 4, 8 or 16 bars is written once, if **90 %** of it is the same each time: the [networks](chords.md#the-networks) that hear the chords miss some, and players vary them. *Creep* gives `C C E E F F Fm Fm`, *Back to Black* `Am Am Dm Dm F F E E`. Of 1 765 sections, 55 % need eight bars or fewer.

## Sections that come back

`sections.py`, `parts_returns.py`, `analysis/alike.py`; the row *Sections* and **When a section comes back**.

Two things come back with a section: what was asked for in it, and what was played.

**What was asked for.** Before the walk is planned, the marks are *written out*. Where the letter B stands for the second time, every row says what it said when B began for the first time, and its marks inside B come again, as long after its start. So a chorus that is to be loud is loud each time, and one mark says so. A mark that says *here only* ends with its section. After a return the rows go on as they are.

**How long.** Each border falls on the nearest bar, and a chorus could lose a bar that way. So a return is as long as its first time **to the beat**, counted from where it begins. Only if another tempo is asked for is it as long in seconds. A return that is given more time begins its first time again.

**What was played.** A return is planned from its first time, lane by lane and piece by piece. The choice *When a section comes back* says what takes the place of each piece:

| | The piece is |
|---|---|
| *The same* | that piece again |
| *A variation* (at first) | the one nearest to it among other places of its song |
| *A relative* | the one nearest to it in other songs |
| *Something new* | whatever fits; only the marks come back |

**Near** means: with the same notes at the same time. Every beat is cut into four, and in the middle of each quarter it is written down which of the twelve notes the part sounds there, whatever the octave. With $`X`$ and $`Y`$ what two passages sound, as sets of pairs (quarter of a beat, note), the one moved to the other's key, they are alike by the coefficient of Dice (1945):

```math
\ell = \frac{2\,\lvert X \cap Y \rvert}{\lvert X \rvert + \lvert Y \rvert} ,
```

1 if all notes are the same and 0 if none is. The [finer notes](notes.md) are used where they have been read, and else the program's own. In the median the nearest passage of four bars has 0.72 of the bass in common with the first one if it is from the same song, 0.75 of the harmony and 0.46 of the voice. In other songs it is 0.44, 0.60 and 0.26. So a song holds real variations of its own passages, and other songs hold relatives.

A candidate for a return then gains, beside what every piece is judged by,

```math
a + 0.5\,\ell - 0.3\,u ,
```

where $`u`$ is [how unlike the two sound](mixed-walks.md#the-sound) and $`a`$ the agreement of its chords: for the harmony with those of the *first time*, and for the bass and the tune with those that sound now. Drums have no notes, so the distance of their [groove](mixed-walks.md#the-patchwork), beat by beat, stands in for $`a`$ and $`\ell`$.

- **Always compared with the first time**, not with the last. Else the section would drift away, as a story does from mouth to mouth.
- **Nothing that is only called a variation.** Where $`\ell`$ is below 0.35 for the bass, 0.45 for the harmony or 0.3 for the tune, the first time is played again as it was. For the drums the limit is a distance of 0.75.
- **A near piece must fit as well.** The harmony of a return is another by now, and the bass nearest to the first one need not go with it. Chosen for nearness alone, the bass agreed by 0.56 and the tune by 0.41. So a near piece is taken only if it agrees by at most 0.05 less than the old one played again would, and they agree by 0.64 and 0.54.
- **Not where something else is asked for.** With another player, tempo or key, a return is chosen by what is asked. Up to two semitones of another key it takes its pieces along.

Walks of three minutes with an introduction and *A B A B C B*, from 33 songs:

| When a section comes back | *The same* | *A variation* | *A relative* | *Something new* |
|---|---|---|---|---|
| Notes in common with the first time | 1 | 0.81 | 0.63 | 0.23 |
| Bass that is played as it was | 100 % | 38 % | 22 % | – |
| Tune that is played as it was | 100 % | 48 % | 48 % | – |
| Harmony that is played as it was | 100 % | 4 % | 2 % | – |
| Agreement of the bass with the harmony, in the returns | 0.70 | 0.63 | 0.69 | 0.72 |
| Agreement of the tune | 0.58 | 0.53 | 0.56 | 0.61 |
| Songs in the walk | 31 | 32 | 40 | 49 |

In the trial, heard from two starts, walks with returns held together more like a song than one without. Between the first three ways there was hardly any difference. What *was* missing is in the next section.

## A walk like a song

`like_song.py`, `song_level.py`, `parts_start.py`; **Like a song…** in the strip.

In the first walks with sections A, B and C sounded too much alike. In songs a section differs from the next by 3.2 dB, and in 46 % of the cases somebody falls silent or joins in. In those walks it was 0.45 dB, and nobody did. Their chords and tunes differed as much as in songs. What was missing is the **arrangement**, and to write one takes knowledge that not everybody has. But every song of the library has one. So a song can be taken as the model: its marks are written down, and other songs play them.

### A song written as marks

The song is read from bar to bar, in blocks of **four bars** from the start of each of its [sections](inside-one-song.md#labelled-structure). Each block says what it does, and a mark is written only where that differs from what holds already:

| Taken over | How it is read | A mark where |
|---|---|---|
| Its sections | the letters of its form | each begins |
| Its chords | those of each section, written once | each new letter begins, and a return whose chords are others |
| Its key | the one in which most of its chords lie | at the start |
| Its tempo | that of the whole song | it is more than 4 % faster or slower |
| How loud it is | as below | it is more than 1 dB away |
| Who rests, and when | a part that plays in less than 35 % of the block's beats, or 14 dB softer than it does on the whole | somebody rests or comes back |
| How busy its parts are | the rank $`q`$ above | it is more than 15 points away |
| Which instruments play (not at first) | the one that leads, for the tune; the one heard over the others, for the harmony | it is another |
| How it ends | for how many of its last bars it is at least 9 dB softer than on the whole | the walk's *Fade out* |

What comes back brings its marks along, so inside a return only what differs from the first time is written, and it holds there only.

**How loud, apart from how many.** A verse without drums is softer because the drums are missing, and for that there is a mark already. Counted again in the loudness, the verse would be soft twice. So the loudness of a block is that of the lanes that play in it, beside what *the same lanes* are in the whole song:

```math
L = 10 \log_{10} \frac{\sum_{\lambda \in B} P_\lambda}{\sum_{\lambda \in B} U_\lambda} ,
```

with $`B`$ the lanes that play in the block, $`P_\lambda`$ the mean power of lane $`\lambda`$ there, and $`U_\lambda`$ its mean power wherever it plays in the song.

### Where it begins

A walk like a song need not begin with the song that happens to play. It begins **where the wishes fit best**, which can be chosen for any patchwork. A place from which the harmony can play for as long as it does at first is worth

```math
2f\,(c + w_{\text{key}} + w_{\text{tempo}}) + \overline{w} - 0.2\, z - 0.015\,\lvert r \rvert ,
```

with $`c`$ the share of it that is on the chords asked for, $`\overline{w}`$ the mean over the lanes of $`2f\,(w_{\text{busy}} + w_{\text{loud}})`$, $`z`$ the number of lanes that should play there and do not, and $`r`$ the semitones by which it is moved. One of the best songs is drawn, so each new walk may begin elsewhere. It matters: for the first eight bars of *Back to Black* it took the harmony from 45 to 75 % on the song's chords that the first piece, too, may be moved in key.

### How well a song can be followed

The dialog lists the songs with a percentage, before any walk is made: for how much of the time the walk's harmony can be expected to have the song's chord. For a block $`b`$ of four bars, let $`s_b`$ be how much of it the best place of another song has, moved by a few semitones, in the mean of the **five** songs that do it best; $`n_b`$ how many half bars of the block have a chord; and $`\omega`$ the share of the song's beats for which the marks say the right chord, as chords are written in a simpler way than they are played. Then

```math
h = \omega\, \frac{\sum_b n_b\, s_b}{\sum_b n_b} .
```

Set beside finished walks, $`h`$ foretells what they reach with a correlation of 0.89, and is off by 0.06 on average. Of 334 songs that can be a model, half have 74 % or more and 207 have 70 % or more, from which *Any good one* draws. At the top is music on few chords: *Surrender* by The Chemical Brothers, *Possibly Maybe* by Björk. *Back to Black* has 86 %, *Bohemian Rhapsody* 77, *Creep* 75 and *Glory Box* 56.

### How near they come

Walks of 170 s like every sixth song of the library. In the trial the planner looked at the model itself for every piece. The program only writes marks:

| | The trial | The program | with a steady tempo |
|---|---|---|---|
| The harmony is on the song's chord | 68 % | 69 % | 74 % |
| Agreement of the bass | 0.56 | 0.71 | 0.71 |
| Agreement of the tune | 0.47 | 0.65 | 0.64 |
| Loudness of its sections, correlation with the song's | 0.88 | 0.92 | 0.87 |
| Lanes that play or rest as the song's do | 96 % | 97 % | 97 % |

So marks are enough, and every one of them can be changed by hand. Such a walk begins with *Follow the wishes* at **100 %** (at 75 % the harmony has the chord for 67 % of the time). A steady tempo comes nearer, as the beats of the songs that carry the harmony drift a little from the model's.

**Loud for loud.** Should a piece for the model's chorus come from a chorus of its own song? By letter this cannot be asked: a letter says which sections of *one* song are alike, and B is a chorus here and a bridge there. In the trials it explained 10 % of the variance of the loudness and 6 % of how busy a section is. By **role** it can: loud sections for loud ones, busy for busy. The marks for loudness and *how busy* see to that by themselves. Between what the model does and what the pieces do in their own songs, the correlation is 0.54 for the loudness and 0.75 for how busy they are.

**Which instruments play** is not taken over at first. Few songs have the same ones, and the harmony is then on the song's chord for 63 % of the time instead of 69.

### When the song plays a part itself

The model is not heard, nor are other versions of it, unless one asks for it: its voice from start to end, for instance, with everybody else from other songs. Then its beats are the walk's, and if it is the harmony that it plays, its chords and its key are there without asking. With its own voice, the others' harmony is on the song's chords for 95 % in *Number 1*, 72 % in *Moon* and 90 % in *Back to Black*.

Two things follow. Marks now belong to moments of *that song*, so in a shorter walk they stay where they are, and the walk just ends sooner. When they were pressed into the shorter time instead, a walk of half the length had its harmony on the chords for 15 % of the time. Now it is 79 %, as in a whole one. And options that could do nothing are out of sight: where the walk starts, its tempo, and the rows that the song decides itself.

## What the songs can do

`who_can.py`, `analysis/chord_habits.py`; the blue in the strip, and the card of a mark.

To ask for what no song has is a waste, and one cannot know it beforehand. So while a mark is placed, the program says **how many songs can** do what it asks.

**A song can** if it has a place of four bars that the walk could play as it is asked to, moved by no more semitones than the options allow, and good enough that the mark would count as met by the limits [above](#what-a-wish-is-worth). Two versions of a song are one. Everything that is asked for at that moment counts together, as few wishes come alone: 47 songs can play `C G Am F`, 64 can carry the harmony at 100 beats a minute, and 8 can do both. With fewer than five songs the tip also names the row that keeps the most away. Loudness does not count for the other rows, as every piece is turned up or down anyway.

**What the number is worth.** 420 walks of 48 s were planned with chords and other wishes by chance:

| Songs that can | none | 1 | 2–4 | 5–9 | 10–19 | 20–49 | 50 or more |
|---|---|---|---|---|---|---|---|
| The harmony is on the chords asked for | 59 % | 66 % | 70 % | 68 % | 70 % | 75 % | 82 % |
| Agreement of the bass | 0.62 | 0.79 | 0.78 | 0.82 | 0.85 | 0.84 | 0.90 |
| Agreement of the tune | 0.48 | 0.60 | 0.66 | 0.73 | 0.75 | 0.75 | 0.85 |
| Walks in which all marks were met | 70 % | 89 % | 89 % | 85 % | 92 % | 94 % | 97 % |

So it foretells how well it will fit. *None* is not *never*: the harmony may be halved into two bars, and a tune need not have the chords in its own song to go with them.

What a library of 355 songs can do is uneven:

- **Any key** is there, for 317 to 321 songs of the 321 that can carry the harmony at all, since they may be moved by two semitones. Without that it would be 94 to 179.
- **Tempo** is where songs are few: 137 at 130 beats a minute, 64 at 100, 15 at 80 and none at 60.
- **Rounds**: 137 songs can play `Dm G C C`, 111 `C F C G`, 47 `C G Am F` and 17 `Am G F E`.

### Habits of chords

Who writes chords without having learnt how can ask the songs. Every change from one chord to the next is counted, both chords lasting half a bar or more, and told in C major or A minor from the key that the chords around it lie in. In the 355 songs:

| After | comes most often |
|---|---|
| C | F 32 %, G 30 %, Dm 9 %, Am 9 % |
| F | C 33 %, G 26 %, Am 8 %, Em 6 % |
| G | C 37 %, F 20 %, Am 16 %, Dm 10 % |
| Am | F 27 %, Dm 24 %, G 15 %, C 10 % |
| Dm | G 27 %, F 15 %, Am 15 %, C 14 % |
| Em | Am 26 %, Dm 25 %, F 18 %, C 7 % |
| E | Am 56 %, F 17 %, C 7 %, Em 5 % |

That F leads home to C nearly as readily as G does is known of rock. In a corpus of 100 classic songs more ways to C come from F than from any other chord (de Clercq & Temperley 2011). The habits are those of the songs the walk may play, so a walk through one artist gets that artist's.

A name such as Dm says little to who has not learnt it, and its sound says everything. So chords can be **heard**: the harmony alone, from the place of a song that has them best, at least **60 %** of it on the chords. Asked for again, another song plays them. For `C G Am F` these are *Someone Like You* and *Let It Be*, for `Am G F E` *Lovesong*.

Keys have habits too. Of 980 pairs of neighbouring sections 782 share their key. Those that change go a fifth up most often (17 %), then a minor third up or a fifth down (13 % each), and hardly ever by a semitone or a tritone. The list of keys is therefore sorted from near to far, beginning with the key that holds before the mark.

## Planning again

`parts_wishes.older`, `PartsWalk.again`; **Plan again from …**.

While a walk plays, it is planned some half a minute ahead, and what is not planned yet simply goes by the marks as they are by then. A change *behind* that line is another matter. The program compares the marks with those that the walk was planned with, and finds for each lane the first beat from which it would have been chosen otherwise.

- **Only the lanes concerned** are made anew. Another wish for the bass leaves the other three as they are, piece by piece. A change of the key, the chords, the tempo or anything of the harmony concerns all four, as the others were chosen to go with it.
- **What comes before stays**, so one can work on the end without losing the beginning.
- **Only what would sound different counts.** To ask for the drums in the lane of the drums, or to repeat the mark before, asks for nothing new.

On the library one lane takes about a tenth of a second and all four up to a second, in walks of three minutes. The new pieces are read from their files before the old ones are let go, so the music does not stop. Only if all four lanes are new and the walk is past the change already does it go back, to two seconds before it.

## Where it fails

- **The library sets the limits.** Rare chords, slow tempos and solos of a trumpet are in few songs, and the more is asked at once, the fewer are left. The strip says so, but cannot change it.
- **A solo seldom fits** another song's harmony (0.35 for a trumpet), and brings a rough change with its own.
- **The tune knows its chords, not its place.** A mark can say that somebody sings in the chorus, but not that the line rises towards its end or that its words go on. How high a tune lies is not asked for either.
- **Sections are as good as the form that was found.** Where the program cuts a song [in the wrong place](inside-one-song.md#how-good-is-it), a walk like it does the same.
- **Chords are plain.** *Creep* turns from F to Fm, and that can be asked for. That a chord has a seventh cannot.
- **Following a model is not composing.** The walk has the form, the chords and the dynamics of a song. What made that song worth writing is not among them.

---

← [Walks that mix parts](mixed-walks.md) · [Contents](index.md) · [Portraits](portraits.md) →
