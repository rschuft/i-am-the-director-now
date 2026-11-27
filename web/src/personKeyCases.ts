// Names and the person key the server gives each (domain/references.py person_key: whitespace collapsed, trimmed,
// case-folded): two names with one key are one person. referenceRules.test.ts checks the page's personKey against
// this table and tests/unit/test_page_rules.py the server's, so the page counts people as the server does. The table
// is the JSON array after "=" (the Python test reads it as JSON).
export const PERSON_KEY_CASES: [string, string][] = [
  ["Anna", "anna"],
  ["  Anna   Berg  ", "anna berg"],
  ["ANNA BERG", "anna berg"],
  ["Anna Berg", "anna berg"],
  ["José", "josé"],
  ["JOSÉ", "josé"],
  ["Strauß", "strauss"],
  ["STRAUSS", "strauss"],
  ["Straße", "strasse"],
  ["ΟΔΥΣΣΕΥΣ", "οδυσσευσ"],
  ["Οδυσσεύς", "οδυσσεύσ"],
  ["ﬁona", "fiona"],
  ["Işık", "işık"],
  ["Dr. Anna-Lena O'Neil", "dr. anna-lena o'neil"],
  ["", ""]
];
