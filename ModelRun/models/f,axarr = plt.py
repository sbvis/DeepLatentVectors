f,axarr = plt.subplots(2,2)
sliceNum = 48
axarr[0,0].imshow(ctArrayZNorm[0,0,sliceNum,:,:], cmap='gray')
axarr[0,1].imshow(x_rec.detach().numpy()[0,0,sliceNum,:,:], cmap='gray')
axarr[1,0].imshow(ctArrayPoisonedZNorm[0,0,sliceNum,:,:], cmap='gray')
axarr[1,1].imshow(x_rec_poisoned.detach().numpy()[0,0,sliceNum,:,:], cmap='gray')
plt.show()
