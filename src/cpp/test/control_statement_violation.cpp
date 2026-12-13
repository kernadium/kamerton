// negative control: SOURCE_COMPLEXITY exceeds 10 control statements.
// Owner: CPP; only the exact-diagnostic quality control may lint this fixture.
// This is not McCabe; eleven if statements stay below the 80-line limit.

unsigned int control_statement_violation(unsigned int value) {
  if (value != 0U) {
    --value;
  }
  if (value != 0U) {
    --value;
  }
  if (value != 0U) {
    --value;
  }
  if (value != 0U) {
    --value;
  }
  if (value != 0U) {
    --value;
  }
  if (value != 0U) {
    --value;
  }
  if (value != 0U) {
    --value;
  }
  if (value != 0U) {
    --value;
  }
  if (value != 0U) {
    --value;
  }
  if (value != 0U) {
    --value;
  }
  if (value != 0U) {
    --value;
  }
  return value;
}
