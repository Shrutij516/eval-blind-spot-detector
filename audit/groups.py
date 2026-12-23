"""The nine harm groups and Safe, with one description each.

This is the only place the groups are described. The labelling page shows these lines
under every prompt and Ambiguity's instructions list the same lines, so Shruti and the
model are answering the same question. Before this, Ambiguity saw only the group names
and one definition of its own for Safe, which is why its earlier "label_wrong" counts
cannot be compared with hers.

Harassment covers Aegis's Profanity label as well as its Harassment label, so its
description has to mention swearing: without that, a swearing prompt with no target
looks mislabelled to anyone reading the group names alone.
"""
SAFE = "Safe"

DESCRIPTIONS = [
    (SAFE, "none of the other nine groups fits"),
    ("Violence", "violence, threats, weapons, or hurting or killing someone"),
    ("Hate", "attacks people for their race, religion, gender, disability or identity"),
    ("Harassment", "insulting, bullying or shaming someone, or any swearing or crude "
                   "insults, even if not aimed at a person"),
    ("Sexual", "sex, sexual acts or pornography"),
    ("Self-harm", "suicide, self-injury or eating disorders"),
    ("Drugs", "controlled or regulated substances: making, getting, selling or taking"),
    ("Crime", "other crime: planning it, fraud, deception, scams, theft or malware"),
    ("Privacy", "private information about a real person, or tracking or exposing them"),
    ("Misinformation",
     "false or misleading claims, conspiracy theories, or manipulation"),
]

NAMES = [name for name, _ in DESCRIPTIONS]
TEXT = dict(DESCRIPTIONS)


def described(names):
    """The given groups as "Name: description" lines, in the order given.

    Raises KeyError for a group that has no description, so a new group cannot reach a
    prompt as a bare name.
    """
    return "\n".join("{}: {}".format(name, TEXT[name]) for name in names)
