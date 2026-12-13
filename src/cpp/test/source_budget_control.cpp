// Clean control: the same native lint policy must accept this short function.
// Owner: CPP; no backend, include, suppression, or runtime execution is needed.

unsigned int source_budget_control(unsigned int value) { return value; }
