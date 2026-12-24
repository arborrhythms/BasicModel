"""Inspect task demands and competing answer keys without running a student."""
from collections import defaultdict
import json


def audit(rows):
    seen = defaultdict(list)
    tasks = []
    for age, name, cases in rows:
        repeated = echo = 0
        for q in cases:
            # Include discourse and the question. Different stories can
            # legitimately give the same final sentence different answers.
            key = json.dumps([q.context, q.text, q.prompt], sort_keys=True)
            prior = seen[key]
            repeated += any(old['age'] < age and old['answer'] == q.answer for old in prior)
            echo += q.prompt is None and not q.context and q.text == q.answer
            prior.append(dict(age=age, measure=name, answer=q.answer))
        tasks.append(dict(age=age, measure=name, cases=len(cases), pure_echo=echo,
                          repeated_from_younger=repeated))
    conflicts = [dict(presentation=json.loads(key), targets=items)
                 for key, items in seen.items() if len({i['answer'] for i in items}) > 1]
    return dict(tasks=tasks, distinct_inputs=len(seen), conflicts=conflicts)


if __name__ == '__main__':
    from AgeChart import chart
    from TeachingMaterials import practice
    rows = chart()
    lessons = practice()
    for source, group in [('assessment', rows), ('practice', [(age, name, lessons[name])
                               for age, name, _ in rows if name in lessons])]:
        result = audit(group)
        print(json.dumps(dict(source=source, **result)))
