declare module "d3-flextree" {
  export interface FlextreeNode<Datum> {
    data: Datum;
    x: number;
    y: number;
    xSize: number;
    ySize: number;
    depth: number;
    parent: FlextreeNode<Datum> | null;
    children?: FlextreeNode<Datum>[];
    each(callback: (node: FlextreeNode<Datum>) => void): this;
  }

  export interface FlextreeOptions<Datum> {
    children?: (data: Datum) => Iterable<Datum> | null | undefined;
    nodeSize?:
      | [number, number]
      | ((node: FlextreeNode<Datum>) => [number, number]);
    spacing?:
      | number
      | ((a: FlextreeNode<Datum>, b: FlextreeNode<Datum>) => number);
  }

  export interface FlextreeLayout<Datum> {
    (root: FlextreeNode<Datum>): FlextreeNode<Datum>;
    hierarchy(
      data: Datum,
      children?: (data: Datum) => Iterable<Datum> | null | undefined
    ): FlextreeNode<Datum>;
  }

  export function flextree<Datum = unknown>(
    options?: FlextreeOptions<Datum>
  ): FlextreeLayout<Datum>;
}
