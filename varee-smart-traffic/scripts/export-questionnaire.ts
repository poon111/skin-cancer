// Writes docs/QUESTIONNAIRE.md (all questions, Thai + English) from the live definitions. Run: npm run questionnaire
import { writeFileSync } from 'node:fs';
import { DEFAULT_SETTINGS } from '../src/config/defaults';
import { surveyDefs } from '../src/services/surveyDefs';

const defs = surveyDefs(DEFAULT_SETTINGS);
const names = { A: 'Form 1 / Survey A', B: 'Form 2 / Survey B', C: 'Form 3 / Survey C' } as const;
let md = `# Questionnaire (all questions)\n\n_Generated from \`src/services/surveyDefs.ts\` (kept identical to \`google-apps-script/config.gs\` by a unit test). Do not edit by hand — run \`npm run questionnaire\`._\n\nAll surveys are anonymous. **Area names are generic placeholders until the school confirms real ones.**\n\n`;
for (const k of ['A', 'B', 'C'] as const) {
  const d = defs[k];
  md += `## ${names[k]}\n**${d.th}**  \n${d.en}\n\n`;
  let n = 0;
  for (const q of d.questions) {
    if (q.section) md += `\n### ${q.section.th} / ${q.section.en}\n\n`;
    if (q.type === 'consent') { md += `**Consent** *(required)* — ${q.th}\n\n`; continue; }
    n++;
    md += `${n}. **${q.th}**${q.required ? ' *' : ''}  \n   _${q.en}_  \n`;
    if (q.options) md += `   ${q.type === 'multi' ? '☐' : '○'} ` + q.options.map((o) => o.th).join(' · ') + '\n';
    if (q.type === 'scale') md += `   1 (${q.lowTh}) … 5 (${q.highTh})\n`;
    if (q.type === 'date') md += `   (date)\n`;
    md += '\n';
  }
}
md += `\\* = required. Answer ranges (delay, distance, time, drop-off duration) are stored as ranges; analytics use range midpoints.\n`;
writeFileSync(new URL('../docs/QUESTIONNAIRE.md', import.meta.url), md);
console.log('wrote docs/QUESTIONNAIRE.md');
