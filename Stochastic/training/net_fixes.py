# fixing petri net for simulator (just syntax change)
# if an AND join directly follows a loops XOR Gate, the simulator fires the loop indefinetly
# a silent transition is added between the XOR Gate and the END join

from pm4py.objects.petri_net.utils import petri_utils

def fix_AND_joins(net):
    for place in list(net.places):
        out_arcs = list(place.out_arcs)
        if len(out_arcs) < 2:
            continue
        for arc in out_arcs:
            trans = arc.target
            if len(list(trans.in_arcs)) < 2:
                continue

            new_place = petri_utils.add_place(net, name = place.name + '_prejoin_' + trans.name)
            new_trans = petri_utils.add_transition(net, name = 'tau_prejoin_' + place.name + trans.name)

            petri_utils.add_arc_from_to(place, new_trans, net)
            petri_utils.add_arc_from_to(new_trans, new_place, net)
            petri_utils.add_arc_from_to(new_place, trans, net)
            petri_utils.remove_arc(net, arc)
    return net
