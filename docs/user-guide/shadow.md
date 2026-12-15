[User guide](index.md) › Shadow

# Shadow

While a song plays, a second voice plays stretches of **other** songs that sound like it at that
moment, in a space you choose, switching to new matches as the song goes on. You hear what
"similar" means in each space; with short blocks it becomes a collage, a sound of its own; with
long ones, something like a DJ moving between records.

Turn it on with the **Shadow** button, here or in the player bar, and play a song. The whole song's
shadow is planned in the background (about a second of one processor core); then the voice plays along, pausing, seeking
and stopping with the player. Any change of song, space, songs or option plans it again; the old
shadow plays until the new one is ready. The status line says how many pieces from how many songs
were found.

**Preset** sets every option at once (changing one makes it *Custom*):

| Preset | Sounds like |
|---|---|
| Collage | a new song every beat, among the three best matches: choppy, a collage |
| Patchwork (default) | a new song every 4 beats, slightly smoothed |
| Drift | blocks of 4–16 beats cut where the matches are best, joined smoothly |
| Sections | blocks follow the song's sound states (4–32 beats) |
| DJ | long passages (16–64 beats) running free, joined smoothly, crossfaded over a beat |

**Where the matches come from**:

- **Space**: the toolbar's (default) or another one: timbre finds the same instruments, harmony the
  same chords, and so on.
- **Songs**: all songs of the space, the checked ones, one artist or one album. The playing song
  and other versions of it (same title once "(Live)", "- Remastered" and the like are cut off)
  are always left out; **Not its artist** leaves out its artist too.

**Blocks**: where the shadow may switch to another passage. **Every N beats**; **at state changes**
(a change starts a block once the current one has lasted *Min* beats; blocks longer than *Max* are
split); or **adaptive**, between *Min* and *Max* beats, cut where the next block's match is best.
Silence in the song is never shadowed.

**Choosing each passage**: a passage of another song is compared beat by beat with the block, and
scored on how close it is and how well it **joins** what the shadow has just played:

- **Look back**: how many beats just played are compared with what precedes each candidate in
  its own song (0: closeness alone). **Join** weighs the join against closeness (0–1). The natural
  continuation of the passage playing joins perfectly, so a high join keeps passages going: the
  smoothness knob.
- **Variety**: picks among the best N matches, weighted towards the best (1: always the best).
  **Seed** (with **New**): another seed, another shadow; the same seed gives the same shadow again.
- **No repeats**: a song is not picked again within this many blocks.
- **Longest run**: beats a passage may be continued before the shadow must move on (otherwise a
  high join can stay on one song for good).

**Fit**: songs have different tempos, so a matched passage rarely lasts exactly as long as its
block. **Cut and fill** (default) plays only the matched beats, cut at the block's end if longer;
if shorter, the rest of the block is filled by the best match for those beats. **Free** plays the
block's length from the matched moment, running over the passage's own beats. **Stretch** plays
the matched beats stretched or squeezed to the block's length, pitch kept, so the shadow keeps the
song's beat (a passage needing more than twice or half its length plays free). Stretching blurs
drum hits a little. **Crossfade**
between pieces, in milliseconds (a few against clicks) or in beats of the playing song. **Groove**
(25 % by default): how much passages must also match the playing song's groove (the rhythm inside
the beat and the percussion), as a share of the sound; *off* matches the sound alone.

**Sound**: each piece is brought to the loudness of the moment it shadows. **Balance**: in the
middle (default) both voices at full level, the shadow as loud as the song; towards *song* the
shadow goes down (off at the end), towards *shadow* the song does. **Pan**: where the shadow sounds
(default fully right; the song stays in the middle). The two voices play through separate outputs
and may drift apart by a few hundredths of a second; the shadow is put back in place when they
drift further.

**Now** names the song the shadow plays, where its passage starts, how far it is from the playing
moment (in the space), and whether it continues the previous passage or fills the rest of a block.
Click the song to play it in the player from there (it then gets a shadow of its own). The 3D views
mark the shadow's moment with a triangle in its song's colour.

**Export** writes a WAV file, in the background: *the song with its shadow* or *the shadow alone*,
as heard (the same plan, balance and pan).

---

← [Audition](audition.md) · [Contents](index.md) · [Walks](walks.md) →
