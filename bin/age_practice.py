"""Practice for the text measures above echo. Assessment owns the reserved cases."""
from collections import defaultdict

from AgeChart import Question, early_lessons


def practice():
    rows = defaultdict(list)
    names = sorted({q.answer for q in early_lessons('train')['one word']})
    def add(task,text,answer=None,prompt=None,context=()):
        rows[task].append(Question(text,text if answer is None else answer,prompt,context))
    for i,name in enumerate(names):
        other,third,fourth=(names[(i+n)%len(names)] for n in (1,2,3))
        add('Felix',name)
        add('Felix',f'This is {name}.',name,'What is this?')
        add('twenty words',name)
        add('twenty words',name.lower())
        add('test_echo_a_sentence_of_two_words',f'{name} walks.')
        add('Felix ran',f'{name} walked',name,'Who walked?')
        add('what is cat ?',f'{name} is a bird','bird',f'What is {name}?')
        add('three-word lesson sentences',f'{name} is here.')
        add('reading_two',f'{name} {other}')
        add('This is Felix.',f'This is {name}.',name,'What is this?')
        add('cat is on mat',f'{name} is on the bench',name,'Who is on the bench?')
        add('the cat ran',f'the {name} ran',name,'what ran ?')
        add('four-word lesson sentences',f'{name} is a bird.')
        add('what sleeps ?',f'the {name} sleeps',name,'what sleeps ?')
        add('he ran','he walked',name,'who walked ?',(f'{name} rested',))
        add('the fast cat ran',f'the tall {name} ran',name,'what ran ?')
        add('longest sentences and held out',f'{name} and {other} are both here.')
        add('adverb',f'{name} ran slowly','slowly',f'how did {name} run ?')
        add('bigger than',f'{name} is bigger than {other}',name,f'what is bigger than {other} ?')
        add('reading_four',f'{name} {other} {third} {fourth}')
        for task,parts in [('count to four',[name,'is','here']),
                           ('count every word once',[name,other]),
                           ('count to nine',[name,'and',other,'are','both','in','the','room'])]:
            text=' '.join(parts)+'.'
            count=len(parts)+1
            add(task,text,' '.join(str(n) for n in range(1,count+1)))
            if task=='count every word once':
                add(task,text,str(count),'How many words?')
    for value in (False,True):
        word=str(value).lower()
        add('not',f'It is not {word}.',str(not value).lower())
        for other in (False,True):
            for op,result in [('and',value and other),('or',value or other)]:
                add('and and or',f'{word} {op} {str(other).lower()}.',str(result).lower())
    return rows
