## 0.11.0 (2026-12-14)

### Feat

- matrix polynomial from scalar polynomial (#194)

### Perf

- direct degree in from trusted data (#193)
- transpose as a trusted data method (#191)

## 0.10.0 (2026-09-17)

### BREAKING CHANGE

- any code that relies on the previous order will fail
or produce unexpected results as the polynomial ordering is changed.

### Feat

- concatenation and block of matrix polynomials (#182)

### Refactor

- switch to pure lexicographical order in polynomial creation (#175)

### Perf

- optimize polynomial operations via trusted data method (#179)

## 0.9.0 (2026-09-09)

### Feat

- element-wise multiplication and division with matrix polynomials (#169)
- add matrix transpose method (#168)

## 0.8.0 (2026-09-03)

### Feat

- matrix multiplication (#159)

## 0.7.1 (2026-09-02)

### Fix

- in-place mutation in _domain_expansion (#157)

## 0.7.0 (2026-08-25)

### Feat

- addition and subtraction with matrix polynomials (#146)

## 0.6.1 (2026-08-24)

### Fix

- reject empty arrays in polynomial creation (#144)

## 0.6.0 (2026-08-24)

### Feat

- remove extra variables with squeeze method (#143)

## 0.5.0 (2026-08-06)

### Feat

- matrix polynomials (#117)

## 0.4.1 (2026-07-13)

### Refactor

- abstract base class (#94)

## 0.4.0 (2025-08-13)

### Feat

- latex representation on jupyter notebook (#42)

## 0.3.0 (2025-08-13)

### Feat

- multiplication and division (#40)

## 0.2.0 (2025-08-06)

### Feat

- partial derivatives (#31)
- zeros polynomial (#29)
- add method to prune empty monomials (#27)
- addition/subtraction (#19)
- **exponents**: sparse representation (#20)
- add method to shift variables (#8)
- add comparison and equality operators (#5)
- add quadratic form creation method (#4)
- evaluate polynomial at a point using __call__
- add univariate polynomial method

### Fix

- **prune**: return zeros polynomial when all coefficients are zero (#30)
- polynomial evaluation without constant terms (#24)
- get python builtin in degree attribute
- remove squeeze in coefficients conversion

### Refactor

- simplify internal representation to full polynomial

### Perf

- full_exponents algorithm (#15)
