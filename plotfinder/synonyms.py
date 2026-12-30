"""Everyday words people use for things plot summaries call something else."""

from rag_pipeline.text import tokenize

GROUPS = """
father dad daddy
mother mum mom mama
child kid boy girl
man guy bloke dude
woman lady
teenager teen
friend buddy mate pal
husband wife spouse married marriage
police cop officer
detective investigator sleuth
killer murderer
murder kill
thief robber burglar
gangster mobster mafia mob
soldier troops marine
robot android machine
computer AI
alien extraterrestrial
creature monster beast
ghost spirit haunted
magician illusionist
magic spell
wizard sorcerer
doctor physician
psychiatrist therapist shrink
teacher trainer coach mentor
student pupil trainee
prison jail
prisoner inmate convict
television TV
film movie cinema
car vehicle
ship boat
plane aeroplane airplane aircraft
rubbish trash garbage
money cash fortune
poor penniless poverty broke
rich wealthy millionaire
funeral death die dead
memory remember forget
startup company business
beach shore seaside
ocean sea underwater
planet world
""".strip().splitlines()

_RELATED: dict[str, set[str]] = {}
for _line in GROUPS:
    _group = set(tokenize(_line))
    for _word in _group:
        _RELATED.setdefault(_word, set()).update(_group - {_word})


def related(token: str) -> set[str]:
    """Stemmed synonyms of a stemmed token, without the token itself."""
    return _RELATED.get(token, set())
