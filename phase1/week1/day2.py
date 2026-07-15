import numpy as np

# axis = np.array([[1,2,3,4],[2,2,3,4],[3,2,3,4]])

# print(axis.sum(axis=0))
# print(axis.sum(axis=1))
# print(axis.shape)


# axis_3_1 = np.array([[1],[2],[3]])

# print(axis_3_1.shape)

# print(np.sum(axis_3_1, axis=0).shape)

# print(np.sum(axis_3_1, axis=1).shape)


bitmap = np.random.randint(0,255,(100,100,3)).astype(np.float32)

average = np.array([1,2,3],dtype=np.float32)

print(bitmap[0][0])


newBitmap = bitmap - average

print(newBitmap[0][0])