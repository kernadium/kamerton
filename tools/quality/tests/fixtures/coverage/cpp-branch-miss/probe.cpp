// COV001_CPP_BRANCH_MISS probe: one decision whose false edge never runs.
namespace {

int classify(int value) {
    if (value > 0) {
        return 1;
    }
    int adjusted = value - 1;
    adjusted *= 2;
    adjusted += 7;
    return adjusted;
}

}  // namespace

int main() {
    return classify(3) == 1 ? 0 : 1;
}
