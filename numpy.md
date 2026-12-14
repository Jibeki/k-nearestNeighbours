build-in functions:
shape -> length of an each dimension
reshape() -> change the shape of an array
dtype('') -> access the data type

creating arrays:
diag

Data types in NumPy (supported by numpy)?
numpy int and python int are not the same.
numpy array requires all of its elements to the same data type.

A view of an array is a distinct object from the original array in Python, but it
references the same place in memory. Thus, when you change elements in a view,
you also change the array it references.

Fancy indexing always returns a copy.

Array Broadcasting
