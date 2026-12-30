"""What a company asks the reader model: the open questions of its sentence patterns, and step words its own records do not explain."""
from team5 import patterns
from team5.lexicon import Lexicon


def company_texts(view):
    lex = Lexicon(view)
    return patterns.unsettled(view, patterns.Sentences(view, lex)) + lex.unnamed
