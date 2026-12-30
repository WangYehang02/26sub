// Independent check of a closed five-fit weight cell. All vectors are sorted
// in ascending order. Verification uses quadratic DP instead of a line queue.
// The Python caller checks array shape, integer type and arithmetic ranges.
#include <algorithm>
#include <cstdint>
#include <vector>

using Integer = std::int64_t;
using Scores = std::vector<Integer>;
constexpr Integer S = 1000000000000LL;

Integer rounded_up(Integer num, Integer den) {
    return (S * num + den - 1) / den;
}

Integer rounded_down(Integer num, Integer den) {
    return (S * num) / den;
}

Integer precision_sum(const Scores& low, const Scores& high,
                      const Scores& negatives, bool lower) {
    const int p = static_cast<int>(low.size());
    if (lower) {
        Integer total = 0;
        for (int i = 0; i < p;) {
            int j = i + 1;
            const Integer v = low[p - 1 - i];
            while (j < p && v == low[p - 1 - j]) ++j;
            const Integer ge = negatives.end() -
                std::lower_bound(negatives.begin(), negatives.end(), v);
            const Integer gt = negatives.end() -
                std::upper_bound(negatives.begin(), negatives.end(), v);
            Integer best = INT64_MAX, prefix = 0;
            for (int t = i; t <= j; ++t) {
                if (t > i) {
                    if (high[p - t] <= v) break;
                    prefix += rounded_down(t, t + gt);
                }
                best = std::min(best, prefix + (j - t) * rounded_down(j, j + ge));
            }
            total += best;
            i = j;
        }
        return total;
    }

    Scores dp(p + 1, 0);
    for (int j = 1; j <= p; ++j) {
        const Integer top = high[p - j];
        const Integer ge = negatives.end() -
            std::lower_bound(negatives.begin(), negatives.end(), top);
        const Integer term = rounded_up(j, j + ge);
        for (int i = j - 1; i >= 0 && low[p - 1 - i] <= top; --i) {
            dp[j] = std::max(dp[j], dp[i] + (j - i) * term);
        }
    }
    return dp.back();
}

// w is a row-major vertex matrix. z holds the fixed doubled ranks by item.
// The common dyadic denominator cancels from every threshold comparison.
extern "C" Integer independent(int n, int m, const Integer* w, const Integer* z,
                               const std::uint8_t* labels, int lower) {
    Scores a, b, c;
    for (int i = 0; i < n; ++i) {
        Integer lo = INT64_MAX, hi = 0;
        for (int vertex = 0; vertex < m; ++vertex) {
            Integer value = 0;
            for (int s = 0; s < m; ++s) {
                value += z[i * m + s] * w[vertex * m + s];
            }
            lo = std::min(lo, value);
            hi = std::max(hi, value);
        }
        if (labels[i]) {
            a.push_back(lo);
            b.push_back(hi);
        } else {
            c.push_back(lower ? hi : lo);
        }
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    std::sort(c.begin(), c.end());
    return precision_sum(a, b, c, lower != 0);
}
