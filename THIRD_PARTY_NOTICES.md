# Third-Party Notices

This project includes and builds on third-party open-source software. The relevant
copyright notices and license texts are reproduced below.

---

## VERSE

The agent-harness evolution engine in `verse/` is derived from **VERSE**
(<https://github.com/wzekai/VERSE>), used under the MIT License.

```
MIT License

Copyright (c) 2026 Zekai Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## GEPA

`verse/evolution/gepa_search.py` ports two functions,
`remove_dominated_programs` and `select_program_candidate_from_pareto_front`,
near-verbatim from **GEPA**'s `gepa_utils` (<https://github.com/gepa-ai/gepa>),
used under the MIT License.

```
MIT License

Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Reimplemented baselines

The AFlow and GEPA baseline arms, and the Reflexion baseline component, are
independent reimplementations written for this engine; they are not copies of the
original projects' code (aside from the two GEPA functions noted above). They are
based on the following works, cited here for attribution:

- **AFlow** — Zhang et al., *AFlow: Automating Agentic Workflow Generation*,
  ICLR 2025. Official repo: <https://github.com/FoundationAgents/AFlow>.
- **GEPA** — Agrawal, Khattab, Klein, Zaharia, *GEPA: Reflective Prompt Evolution
  Can Outperform Reinforcement Learning*, arXiv:2507.19457. Official repo:
  <https://github.com/gepa-ai/gepa>.
- **Reflexion** — Shinn et al., *Reflexion: Language Agents with Verbal
  Reinforcement Learning*, NeurIPS 2023.
