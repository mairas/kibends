# Return vias

A signal via that changes layers needs a ground via near it to carry its
return current. kibends draws ground vias and signal vias toward each
other, so that a moving signal via keeps its return vias near and a
moving stitching via stays near the signal vias it serves. The barrel of
a plated through-hole pad joins the layers as a via does, so pads take
part too.

## Ground nets

kibends finds the ground nets on its own:

1. the nets with copper zones on at least two inner layers;
2. otherwise `GND`, if it has zones, vias or pads;
3. otherwise none, and vias are not drawn together.

A power net poured on two inner layers counts as ground by the first
rule. Where that is wrong, type the ground nets in the panel's Ground nets
field, or give them with `--ground-nets` on the command line. The panel
shows the nets it found and how it found them.

A via on a ground net is a ground via. A via on any other net, power nets
included, is a signal via here. Every via takes part, selected or not, but
only selected vias that may move do move, and two vias affect each other
only where they share a layer.

Plated through-hole pads take part as well. A pad moves only with a
footprint that moves (`--move-footprints`), and acts on vias from wherever
it is. A pad on a
ground net is a return for signal vias. A pad on any other net draws
ground vias only where it changes layers: when tracks or zones of its net
connect to it on at least two copper layers. A pin with a track on one
layer alone leaves ground vias where they are. SMD pads, unplated holes
and pads with no net take no part.

## How vias are drawn together

A ground via and a signal via within the attraction range of each other,
centre to centre, pull each other (3 mm by default). Each still keeps its
clearance from the other, and the push that keeps all copper away from
other nets' copper (Repulsion) holds them apart before that: it grows as
the gap closes, so two vias with nothing else near rest at one distance
beyond their clearance, wherever they start, as long as the push ends
before the pull does (below). The gap they keep past the distance they
must keep grows with the via size, since the pull acts between their
centres and the push on the gap between their copper, and stays less
than Repulsion's range.

The push reaches Repulsion's range beyond the distance the vias must
keep, and the pull ends at Attraction's range, centre to centre. That
one rest needs the distance they must keep plus Repulsion's range to
stay below Attraction's range. Two 0.6/0.3 mm vias at 0.127 mm clearance
must keep their centres 0.727 mm apart, so at the default Attraction's
range of 3 mm they rest with Repulsion's range below about 2.27 mm; a
zone clearance that asks for more (below) lowers that. Past it the push
outlasts the pull: the vias can be pushed apart beyond the pull's reach,
and nothing draws them back. The defaults, 1.5 mm and 3 mm, are inside
for every pair that must keep its centres less than 1.5 mm apart.

A pad pulls a via of the other kind in the same way, but the distance runs
from the via's centre to the wall of the pad's hole, so a large pin
reaches as far beyond its hole as a via does beyond its centre. A pad only
pulls: the via keeps its clearance from the pad's copper and hole as from
any other copper, and rests where that push balances the pull.

Where the ground via stays in a zone of its net
([Vias in zones](selection.md#vias-in-zones)), the zone's fill must keep
its clearance from the signal via, and the gap is measured from the
distance that asks for, where it is more than the netclass and hole rules
ask. For the vias below, KiCad's default zone clearance of 0.5 mm asks for
more; a zone clearance of 0.2 mm does not, and changes nothing.

With the defaults, a signal via and a ground via with nothing else near,
or a signal via beside a ground pad 1.7 mm across with a 1 mm hole, rest
this far past the distance they must keep, in mm:

| Vias, diameter/drill | Netclass clearance | Two vias | Ground via in a 0.5 mm zone | Signal via beside a ground pad |
|---|---|---|---|---|
| 0.4/0.2 mm | 0.127 mm | 0.10 | 0.30 | 0.19 |
| 0.4/0.2 mm | 0.2 mm | 0.13 | 0.30 | 0.23 |
| 0.6/0.3 mm | 0.127 mm | 0.21 | 0.41 | 0.25 |
| 0.6/0.3 mm | 0.2 mm | 0.27 | 0.41 | 0.32 |
| 0.8/0.4 mm | 0.127 mm | 0.40 | 0.55 | 0.34 |
| 0.8/0.4 mm | 0.2 mm | 0.50 | 0.55 | 0.43 |

The tracks and copper around a via move it from there. A signal via on a
straight route with a return via 1.5 mm across ends 1.66 mm from it, where
the two vias alone would rest 1.07 mm apart, since its tracks keep their
own margin from the return via; the route ends about 19 µm shorter than
with Attraction 0.
Copper or tracks that press a via toward the other shorten the gap, down
to the clearance where space is tight.

Raise Attraction to draw vias closer against the copper and tracks around
them, or lower it to let them balance farther apart. More Repulsion or a
longer range holds them farther apart too, along with all other copper.

## Stitching vias spread apart

Ground vias of one net push each other apart, within the repulsion range
beyond their rings and clearance, as hard as Repulsion sets. So do the
vias of any other net with a copper zone, such as a power plane on one
inner layer; toward vias of other nets they stay signal vias. Unlike the
push from other nets' copper, this one stays bounded as the vias close
in, so they spread without walling each other off. Stitching vias drawn toward a signal via
then spread around it instead of bunching up. A selected grid of ground
stitching vias that is denser than that spreads, as far as the zones it
connects to allow, and moves out of the way of signal routes that pass
through it. At the defaults, a grid of 0.6 mm vias at 0.2 mm clearance
spreads when its pitch is below 2.3 mm. Selecting the stitching vias lets the routes become shorter,
but the run takes longer, the more so the more vias move. Add free vias
(`--add-free-vias`) selects the stitching vias near the selection for you
([Stitching vias](selection.md#stitching-vias)).

A pad pushes the vias of its net that spread away in the same way, from
the wall of its hole, when it takes part. A pad of another ground net is only copper to
keep clear of.

Ground vias of two different ground nets keep their clearance and repel
each other like other copper.

## Turning it off

Attraction 0 turns off both the pull and the push between vias, and the
pads' pull and push with them. Ground nets are then not looked for, and
the Ground nets field (`--ground-nets`) and Add free vias
(`--add-free-vias`) are ignored. A board where no ground net is found has
no pull or push either.
