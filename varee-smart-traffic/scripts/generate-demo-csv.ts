// Writes data/demo-data.csv (SYNTHETIC records). Run: npm run demo-data
import { writeFileSync } from 'node:fs';
import { demoRecords } from '../src/services/demoData';
import { CSV_COLUMNS, recordToRow } from '../src/utils/records';
import { toCSV } from '../src/utils/csv';

const csv = toCSV(demoRecords().map(recordToRow), CSV_COLUMNS);
writeFileSync(new URL('../data/demo-data.csv', import.meta.url), csv + '\n');
console.log(`wrote ${demoRecords().length} synthetic rows`);
