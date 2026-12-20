/** 0.97743 → "97,74" (česká desetinná čárka). */
export function percent(x: number) {
  return (100 * x).toFixed(2).replace(".", ",");
}
